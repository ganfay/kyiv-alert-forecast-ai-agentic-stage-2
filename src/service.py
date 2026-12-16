"""Reusable forecast service layer for CLI, bots, and web APIs."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone, tzinfo
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import zoneinfo
import joblib
import pandas as pd

from src.data.fetcher import (
    DEFAULT_SNAPSHOTS_DIR,
    DEFAULT_VOLUNTEER_CSV,
    PROJECT_ROOT,
    ProgressCallback,
    fetch_kyiv_digital_snapshot,
    fetch_volunteer_dataset,
    get_latest_snapshot,
    parse_snapshot_timestamp,
    sync_datasets,
)
from src.data.parser import (
    parse_kyiv_digital_html,
    parse_volunteer_neighbor_alerts,
    parse_volunteer_neighbor_starts,
    volunteer_dataset_cutoff,
)
from src.features.builder import extract_single_timestamp_features
from src.models.registry import (
    CLIMATOLOGY_FILE,
    CONTINUATION_FILE,
    MODEL_SCHEMA,
    ONSET_FILE,
    PERSISTENCE_FILE,
    ROLLING_FILE,
    SERVED_MODEL_FILES,
    library_versions,
)

KYIV_TZ = zoneinfo.ZoneInfo("Europe/Kyiv")
UTC_TZ = timezone.utc

DEFAULT_MODELS_DIR = PROJECT_ROOT / "reports" / "models"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "reports" / "metrics_test.json"

# The models see the world as it was on their last training day, and war phases change fast.
MODEL_MAX_AGE_DAYS = float(os.environ.get("KYIV_FORECAST_MODEL_MAX_AGE_DAYS", "7"))
# A fresh download can still carry old content. The longest alert since 2022 lasted 12.7 h and the
# longest quiet gap since 2025 was 6.3 days, so anything beyond these limits smells like a stuck source.
MAX_PLAUSIBLE_ALERT_HOURS = 14.0
MAX_PLAUSIBLE_QUIET_HOURS = 7 * 24.0

_MODEL_CACHE: Dict[Tuple[str, int], Any] = {}


def _load_model(path: Path) -> Any:
    """joblib.load with an in-process cache invalidated by file mtime (cheap for bots/APIs)."""
    path = Path(path)
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    model = _MODEL_CACHE.get(key)
    if model is None:
        for stale in [k for k in _MODEL_CACHE if k[0] == key[0]]:
            _MODEL_CACHE.pop(stale, None)
        model = joblib.load(path)
        _MODEL_CACHE[key] = model
    return model


def _content_warnings(
    is_active: bool,
    active_min: float,
    hours_since_end: float,
    alerts_df: pd.DataFrame,
    t_utc: pd.Timestamp,
) -> List[str]:
    """Spot a source that answers but stopped updating: file age alone cannot show that."""
    if is_active and active_min > MAX_PLAUSIBLE_ALERT_HOURS * 60:
        return [
            f"За даними тривога триває вже {active_min / 60:.0f} год. Довшої за 13 год не було з 2022 року: "
            f"схоже, джерело не оновлюється. Не покладайтеся на цей прогноз."
        ]
    known = alerts_df[alerts_df["started_at"] <= t_utc]
    if not is_active and not known.empty:
        quiet_h = (t_utc - known["finished_at"].max()).total_seconds() / 3600.0
        if quiet_h > MAX_PLAUSIBLE_QUIET_HOURS:
            return [
                f"Остання тривога в даних була {quiet_h / 24:.0f} дн тому. Це незвично довго: "
                f"перевірте, чи джерело оновлюється."
            ]
    return []


_REL_OFFSET_REGEX = re.compile(
    r"^-\s*(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|год|m|min|mins|minute|minutes|хв|d|day|days|д)$"
)
_AGO_OFFSET_REGEX = re.compile(
    r"^(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|год|m|min|mins|minute|minutes|хв|d|day|days|д)\s+ago$"
)
_TIME_ONLY_REGEX = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
_FIXED_OFFSET_REGEX = re.compile(
    r"^(?:utc|gmt)?\s*([+-])\s*(\d{1,2})(?::?(\d{2}))?$",
    re.IGNORECASE,
)
_TZ_ALIASES: Dict[str, str] = {
    "kyiv": "Europe/Kyiv",
    "kiev": "Europe/Kyiv",
    "ua": "Europe/Kyiv",
    "ukraine": "Europe/Kyiv",
    "europe/kyiv": "Europe/Kyiv",
    "europe/kiev": "Europe/Kyiv",
    "warsaw": "Europe/Warsaw",
    "berlin": "Europe/Berlin",
    "prague": "Europe/Prague",
    "vilnius": "Europe/Vilnius",
    "london": "Europe/London",
    "paris": "Europe/Paris",
    "ny": "America/New_York",
    "new_york": "America/New_York",
    "chicago": "America/Chicago",
    "la": "America/Los_Angeles",
    "tokyo": "Asia/Tokyo",
}


class ForecastError(Exception):
    """Base error with user-facing Ukrainian message and actionable hint."""

    def __init__(self, message: str, hint: Optional[str] = None):
        super().__init__(message)
        self.message = message
        self.hint = hint


class FutureTimestampError(ForecastError):
    """Raised when requested forecast moment T is in the future."""


class DataStaleError(ForecastError):
    """Raised when cached snapshots cannot safely cover requested moment T."""


class DataSyncError(ForecastError):
    """Raised when downloading required upstream datasets fails."""


class ModelNotReadyError(ForecastError):
    """Raised when trained model artifacts are missing."""


@dataclass
class KyivStatusInfo:
    is_active: bool
    active_started_at_kyiv: Optional[str]
    active_duration_min: float
    hours_since_last_end: float
    last_closed_duration_min: float
    minutes_last_24h: float
    active_started_at_display: Optional[str] = None


@dataclass
class NeighborStartItem:
    region: str
    started_at_kyiv: str
    started_at_utc: str
    minutes_ago: float
    started_at_display: Optional[str] = None


@dataclass
class NeighborActivityInfo:
    starts_last_1h: int
    starts_last_3h: int
    starts_last_6h: int
    kyiv_oblast_starts_last_1h: int
    east_corridor_decay_12h: float
    recent_starts_3h: List[NeighborStartItem] = field(default_factory=list)
    active_neighbors_now: List[NeighborStartItem] = field(default_factory=list)


@dataclass
class FreshnessInfo:
    snapshot_file: str
    snapshot_time_utc: str
    snapshot_age_minutes: float
    volunteer_latest_event_utc: Optional[str]
    warnings: List[str] = field(default_factory=list)
    volunteer_cutoff_utc: Optional[str] = None
    neighbor_data_lag_hours: Optional[float] = None


@dataclass
class ForecastResult:
    moment_t_utc: pd.Timestamp
    moment_t_kyiv: pd.Timestamp
    window_end_utc: pd.Timestamp
    window_end_kyiv: pd.Timestamp
    prob_calibrated: float
    prob_raw: float
    prob_persistence: float
    prob_climatology: float
    prob_rolling_climatology: float
    risk_code: str
    risk_label: str
    kyiv_status: KyivStatusInfo
    neighbor_activity: NeighborActivityInfo
    freshness: FreshnessInfo
    continuation_prob_1h: Optional[float] = None
    all_clear_prob_1h: Optional[float] = None
    warnings: List[str] = field(default_factory=list)
    display_tz: str = "Europe/Kyiv"
    moment_t_display: Optional[pd.Timestamp] = None
    window_end_display: Optional[pd.Timestamp] = None

    def to_dict(self) -> Dict[str, Any]:
        disp_t = self.moment_t_display if self.moment_t_display is not None else self.moment_t_kyiv
        disp_end = (
            self.window_end_display if self.window_end_display is not None else self.window_end_kyiv
        )
        disp_abbr = disp_t.strftime("%Z")
        win_disp = f"[{disp_t.strftime('%Y-%m-%d %H:%M')}, {disp_end.strftime('%Y-%m-%d %H:%M')})"
        if disp_abbr:
            win_disp = f"{win_disp} {disp_abbr}"
        return {
            "display_timezone": self.display_tz,
            "moment_T_utc": self.moment_t_utc.isoformat(),
            "moment_T_kyiv": self.moment_t_kyiv.isoformat(),
            "moment_T_display": disp_t.isoformat(),
            "forecast_window_utc": (
                f"[{self.moment_t_utc.strftime('%Y-%m-%d %H:%M')}, "
                f"{self.window_end_utc.strftime('%Y-%m-%d %H:%M')})"
            ),
            "forecast_window_kyiv": (
                f"[{self.moment_t_kyiv.strftime('%Y-%m-%d %H:%M')}, "
                f"{self.window_end_kyiv.strftime('%Y-%m-%d %H:%M')})"
            ),
            "forecast_window_display": win_disp,
            "risk_code": self.risk_code,
            "risk_label": self.risk_label,
            "kyiv_status_at_T": {
                "is_active": self.kyiv_status.is_active,
                "active_started_at_kyiv": self.kyiv_status.active_started_at_kyiv,
                "active_started_at_display": (
                    self.kyiv_status.active_started_at_display
                    or self.kyiv_status.active_started_at_kyiv
                ),
                "active_duration_minutes": (
                    round(self.kyiv_status.active_duration_min, 2)
                    if self.kyiv_status.is_active
                    else 0.0
                ),
                "hours_since_last_all_clear": (
                    round(self.kyiv_status.hours_since_last_end, 4)
                    if not self.kyiv_status.is_active
                    else 0.0
                ),
                "last_closed_duration_minutes": round(self.kyiv_status.last_closed_duration_min, 2),
                "minutes_last_24h": round(self.kyiv_status.minutes_last_24h, 2),
            },
            "forecast_probability_lgbm_calibrated": round(self.prob_calibrated, 4),
            "forecast_probability_lgbm_raw": round(self.prob_raw, 4),
            "baseline_rolling_climatology": round(self.prob_rolling_climatology, 4),
            "baseline_persistence": round(self.prob_persistence, 4),
            "baseline_climatology": round(self.prob_climatology, 4),
            "continuation_at_T_plus_1h": (
                {
                    "still_active_probability": round(self.continuation_prob_1h, 4),
                    "all_clear_probability": round(self.all_clear_prob_1h, 4),
                }
                if self.continuation_prob_1h is not None and self.all_clear_prob_1h is not None
                else None
            ),
            "neighbor_activity": {
                "starts_last_1h": self.neighbor_activity.starts_last_1h,
                "starts_last_3h": self.neighbor_activity.starts_last_3h,
                "starts_last_6h": self.neighbor_activity.starts_last_6h,
                "kyiv_oblast_starts_last_1h": self.neighbor_activity.kyiv_oblast_starts_last_1h,
                "east_corridor_decay_12h": round(self.neighbor_activity.east_corridor_decay_12h, 4),
                "active_now": [
                    {
                        "region": item.region,
                        "started_at_kyiv": item.started_at_kyiv,
                        "started_at_display": item.started_at_display or item.started_at_kyiv,
                        "started_at_utc": item.started_at_utc,
                        "minutes_ago": round(item.minutes_ago, 1),
                    }
                    for item in self.neighbor_activity.active_neighbors_now
                ],
                "recent_starts_3h": [
                    {
                        "region": item.region,
                        "started_at_kyiv": item.started_at_kyiv,
                        "started_at_display": item.started_at_display or item.started_at_kyiv,
                        "started_at_utc": item.started_at_utc,
                        "minutes_ago": round(item.minutes_ago, 1),
                    }
                    for item in self.neighbor_activity.recent_starts_3h
                ],
            },
            "data_freshness": {
                "snapshot_file": self.freshness.snapshot_file,
                "snapshot_time_utc": self.freshness.snapshot_time_utc,
                "snapshot_age_minutes": round(self.freshness.snapshot_age_minutes, 1),
                "volunteer_latest_event_utc": self.freshness.volunteer_latest_event_utc,
                "volunteer_cutoff_utc": self.freshness.volunteer_cutoff_utc,
                "neighbor_data_lag_hours": (
                    round(self.freshness.neighbor_data_lag_hours, 2)
                    if self.freshness.neighbor_data_lag_hours is not None
                    else None
                ),
            },
            "warnings": list(self.warnings),
        }


@dataclass
class RecentAlertItem:
    started_at_utc: str
    started_at_kyiv: str
    finished_at_utc: Optional[str]
    finished_at_kyiv: Optional[str]
    duration_minutes: Optional[float]
    is_ongoing: bool
    started_at_display: Optional[str] = None
    finished_at_display: Optional[str] = None


@dataclass
class SystemStatus:
    snapshot_exists: bool
    snapshot_file: Optional[str]
    snapshot_time_utc: Optional[str]
    snapshot_age_minutes: Optional[float]
    kyiv_alerts_count: int
    kyiv_active_now: Optional[bool]
    kyiv_latest_event_kyiv: Optional[str]
    volunteer_exists: bool
    volunteer_file: Optional[str]
    volunteer_rows_count: int
    volunteer_latest_event_utc: Optional[str]
    volunteer_age_hours: Optional[float]
    models_ready: bool
    onset_model_path: str
    missing_models: List[str]
    metadata: Optional[Dict[str, Any]] = None
    test_metrics: Optional[Dict[str, Any]] = None
    display_timezone: str = "Europe/Kyiv"
    kyiv_latest_event_display: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def resolve_timezone(tz_spec: Optional[Union[str, tzinfo]] = None) -> Tuple[tzinfo, str]:
    """Resolve IANA name, alias, 'system'/'UTC', or fixed UTC offset into (tzinfo, label)."""
    if tz_spec is None:
        env_tz = os.environ.get("KYIV_FORECAST_TZ", "").strip()
        if not env_tz:
            return KYIV_TZ, "Europe/Kyiv"
        return resolve_timezone(env_tz)

    if isinstance(tz_spec, tzinfo):
        if tz_spec == UTC_TZ:
            return UTC_TZ, "UTC"
        label = getattr(tz_spec, "key", None) or tz_spec.tzname(None) or "Custom"
        return tz_spec, label

    raw = str(tz_spec).strip()
    if not raw:
        return KYIV_TZ, "Europe/Kyiv"

    low = raw.lower()
    if low in {"utc", "z", "gmt", "etc/utc"}:
        return UTC_TZ, "UTC"

    if low in {"system", "local", "auto"}:
        tz_env = os.environ.get("TZ", "").strip().lstrip(":")
        if tz_env and tz_env.lower() not in {"system", "local", "auto"}:
            try:
                return resolve_timezone(tz_env)
            except ForecastError:
                pass
        localtime = Path("/etc/localtime")
        if localtime.exists():
            try:
                resolved = str(localtime.resolve())
                if "/zoneinfo/" in resolved:
                    iana_name = resolved.split("/zoneinfo/", 1)[1]
                    z = zoneinfo.ZoneInfo(iana_name)
                    return z, z.key
            except Exception:
                pass
        local_dt = datetime.now().astimezone()
        return local_dt.tzinfo or UTC_TZ, local_dt.tzname() or "local"

    alias_target = _TZ_ALIASES.get(low)
    if alias_target:
        z = zoneinfo.ZoneInfo(alias_target)
        return z, z.key

    m_off = _FIXED_OFFSET_REGEX.match(raw)
    if m_off:
        sign = m_off.group(1)
        hh = int(m_off.group(2))
        mm = int(m_off.group(3) or 0)
        if hh > 14 or mm >= 60 or (hh == 14 and mm > 0):
            raise ForecastError(
                f"Некоректний UTC-зсув: '{raw}'.",
                hint="Допустимий діапазон: від -14:00 до +14:00 (наприклад '+01:00' або 'UTC-5').",
            )
        delta = timedelta(hours=hh, minutes=mm) * (1 if sign == "+" else -1)
        label = f"UTC{sign}{hh:02d}:{mm:02d}"
        return timezone(delta, name=label), label

    try:
        z = zoneinfo.ZoneInfo(raw)
        return z, z.key
    except Exception:
        for cand in zoneinfo.available_timezones():
            if cand.lower() == low:
                z = zoneinfo.ZoneInfo(cand)
                return z, z.key

    raise ForecastError(
        f"Невідома часова зона: '{raw}'.",
        hint="Приклади: 'Europe/Kyiv', 'Europe/Warsaw', 'UTC', 'system', '+01:00'.",
    )


def _to_utc_datetime(dt: Optional[datetime]) -> datetime:
    if dt is None:
        return datetime.now(UTC_TZ)
    ts = pd.Timestamp(dt)
    if ts.tz is None:
        return ts.tz_localize(UTC_TZ).to_pydatetime()
    return ts.tz_convert(UTC_TZ).to_pydatetime()


def _unit_to_timedelta(amount: float, unit: str) -> timedelta:
    if unit.startswith(("h", "год")):
        return timedelta(hours=amount)
    if unit.startswith(("m", "хв")):
        return timedelta(minutes=amount)
    return timedelta(days=amount)


def _localize_tz_safe(ts_naive: pd.Timestamp, tz_obj: tzinfo) -> pd.Timestamp:
    if isinstance(tz_obj, zoneinfo.ZoneInfo):
        return ts_naive.tz_localize(tz_obj, ambiguous=True, nonexistent="shift_forward").tz_convert(UTC_TZ)
    return ts_naive.tz_localize(tz_obj).tz_convert(UTC_TZ)


def _localize_kyiv_safe(ts_naive: pd.Timestamp) -> pd.Timestamp:
    return _localize_tz_safe(ts_naive, KYIV_TZ)


def parse_user_timestamp(
    ts_input: Union[None, str, datetime, pd.Timestamp],
    now_utc: Optional[datetime] = None,
    tz: Optional[Union[str, tzinfo]] = None,
) -> pd.Timestamp:
    """Parse flexible user timestamp string/object into UTC pd.Timestamp."""
    ref_now = _to_utc_datetime(now_utc)
    if ts_input is None:
        return pd.Timestamp(ref_now.replace(microsecond=0))

    tz_obj, _ = resolve_timezone(tz)

    if isinstance(ts_input, (pd.Timestamp, datetime)):
        ts = pd.Timestamp(ts_input)
        if ts.tz is None:
            return _localize_tz_safe(ts, tz_obj)
        return ts.tz_convert(UTC_TZ)

    raw = str(ts_input).strip()
    low = raw.lower()
    if not raw or low in {"now", "зараз"}:
        return pd.Timestamp(ref_now.replace(microsecond=0))

    m_rel = _REL_OFFSET_REGEX.match(low) or _AGO_OFFSET_REGEX.match(low)
    if m_rel:
        amount = float(m_rel.group(1))
        unit = m_rel.group(2)
        target_dt = ref_now - _unit_to_timedelta(amount, unit)
        return pd.Timestamp(target_dt.replace(microsecond=0))

    m_time = _TIME_ONLY_REGEX.match(raw)
    if m_time:
        hh, mm, ss = int(m_time.group(1)), int(m_time.group(2)), int(m_time.group(3) or 0)
        today_local = ref_now.astimezone(tz_obj).date()
        try:
            naive_dt = datetime(today_local.year, today_local.month, today_local.day, hh, mm, ss)
        except ValueError as exc:
            raise ForecastError(
                f"Некоректний час доби: '{raw}'.",
                hint="Використовуйте формат HH:MM, наприклад '18:30'.",
            ) from exc
        return _localize_tz_safe(pd.Timestamp(naive_dt), tz_obj)

    try:
        ts = pd.to_datetime(raw)
    except Exception as exc:
        raise ForecastError(
            f"Не вдалося розпізнати дату/час: '{raw}'.",
            hint="Приклади: '2026-10-12 18:00', '18:30', '-2h', 'now'.",
        ) from exc

    if pd.isna(ts):
        raise ForecastError(
            f"Некоректна дата/час: '{raw}'.",
            hint="Приклади: '2026-10-12 18:00', '18:30', '-2h', 'now'.",
        )

    if ts.tz is None:
        return _localize_tz_safe(ts, tz_obj)
    return ts.tz_convert(UTC_TZ)


def _classify_risk(is_active: bool, prob: float) -> tuple[str, str]:
    if is_active:
        return "ACTIVE_NOW", "ТРИВОГА ВЖЕ ТРИВАЄ"
    if prob < 0.20:
        return "LOW", "НИЗЬКИЙ"
    if prob < 0.45:
        return "MODERATE", "ПОМІРНИЙ"
    if prob < 0.70:
        return "ELEVATED", "ПІДВИЩЕНИЙ"
    return "HIGH", "ВИСОКИЙ"


class AlertForecastService:
    """High-level orchestration for syncing, status reporting, history, and inference."""

    def __init__(
        self,
        snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
        volunteer_path: Path = DEFAULT_VOLUNTEER_CSV,
        models_dir: Path = DEFAULT_MODELS_DIR,
        metrics_path: Path = DEFAULT_METRICS_PATH,
        default_tz: Optional[str] = None,
    ):
        self.snapshots_dir = Path(snapshots_dir)
        self.volunteer_path = Path(volunteer_path)
        self.models_dir = Path(models_dir)
        self.metrics_path = Path(metrics_path)
        self.default_tz = default_tz

    def _resolve_tz(self, tz: Optional[Union[str, tzinfo]] = None) -> Tuple[tzinfo, str]:
        return resolve_timezone(tz if tz is not None else self.default_tz)

    def sync(
        self,
        force: bool = False,
        now_utc: Optional[datetime] = None,
        progress_callback: Optional[ProgressCallback] = None,
        tz: Optional[Union[str, tzinfo]] = None,
    ) -> SystemStatus:
        """Download or refresh Kyiv Digital and volunteer datasets."""
        try:
            sync_datasets(
                snapshots_dir=self.snapshots_dir,
                volunteer_path=self.volunteer_path,
                force_fetch=force,
                progress_callback=progress_callback,
            )
        except Exception as exc:
            raise DataSyncError(
                f"Не вдалося синхронізувати дані: {exc}",
                hint="Перевірте доступ до інтернету та повторіть `./kyiv-forecast sync`.",
            ) from exc
        return self.status(now_utc=now_utc, tz=tz)

    def reset_cache(self) -> Dict[str, int]:
        """Remove downloaded datasets and trained model artifacts to simulate a cold start."""
        snapshots_removed = 0
        if self.snapshots_dir.exists():
            for path in self.snapshots_dir.glob("stats_*.html"):
                if path.is_file():
                    path.unlink()
                    snapshots_removed += 1

        volunteer_removed = 0
        if self.volunteer_path.exists() and self.volunteer_path.is_file():
            self.volunteer_path.unlink()
            volunteer_removed = 1

        models_removed = 0
        if self.models_dir.exists():
            for path in self.models_dir.glob("*.joblib"):
                if path.is_file():
                    path.unlink()
                    models_removed += 1
            meta_path = self.models_dir / "metadata.json"
            if meta_path.is_file():
                meta_path.unlink()
                models_removed += 1

        return {
            "snapshots_removed": snapshots_removed,
            "volunteer_removed": volunteer_removed,
            "models_removed": models_removed,
        }

    def status(
        self,
        now_utc: Optional[datetime] = None,
        tz: Optional[Union[str, tzinfo]] = None,
    ) -> SystemStatus:
        """Inspect local datasets, latest alert state, and model readiness without network calls."""
        tz_obj, tz_label = self._resolve_tz(tz)
        ref_now = _to_utc_datetime(now_utc)
        snapshot_path = get_latest_snapshot(self.snapshots_dir)

        snapshot_exists = snapshot_path is not None and snapshot_path.exists()
        snapshot_file: Optional[str] = str(snapshot_path) if snapshot_exists else None
        snapshot_time_utc: Optional[str] = None
        snapshot_age_minutes: Optional[float] = None
        kyiv_alerts_count = 0
        kyiv_active_now: Optional[bool] = None
        kyiv_latest_event_kyiv: Optional[str] = None
        kyiv_latest_event_display: Optional[str] = None

        if snapshot_exists and snapshot_path is not None:
            snap_dt = parse_snapshot_timestamp(snapshot_path)
            snapshot_time_utc = snap_dt.isoformat()
            snapshot_age_minutes = max(0.0, (ref_now - snap_dt).total_seconds() / 60.0)
            alerts_df = parse_kyiv_digital_html(snapshot_path)
            kyiv_alerts_count = len(alerts_df)
            if not alerts_df.empty:
                latest_row = alerts_df.iloc[-1]
                kyiv_active_now = bool(pd.isna(latest_row["finished_at"]))
                latest_ev_ts = (
                    latest_row["started_at"] if kyiv_active_now else latest_row["finished_at"]
                )
                kyiv_latest_event_kyiv = latest_ev_ts.tz_convert(KYIV_TZ).strftime(
                    "%Y-%m-%d %H:%M %Z"
                )
                kyiv_latest_event_display = latest_ev_ts.tz_convert(tz_obj).strftime(
                    "%Y-%m-%d %H:%M %Z"
                )

        volunteer_exists = self.volunteer_path.exists()
        volunteer_file: Optional[str] = str(self.volunteer_path) if volunteer_exists else None
        volunteer_rows_count = 0
        volunteer_latest_event_utc: Optional[str] = None
        volunteer_age_hours: Optional[float] = None

        if volunteer_exists:
            neigh_df = parse_volunteer_neighbor_starts(self.volunteer_path)
            volunteer_rows_count = len(neigh_df)
            if not neigh_df.empty:
                volunteer_latest_event_utc = neigh_df["started_at"].max().isoformat()
            vol_mtime = datetime.fromtimestamp(self.volunteer_path.stat().st_mtime, tz=UTC_TZ)
            volunteer_age_hours = max(0.0, (ref_now - vol_mtime).total_seconds() / 3600.0)

        missing_models = [f for f in SERVED_MODEL_FILES.values() if not (self.models_dir / f).exists()]
        models_ready = not missing_models

        metadata: Optional[Dict[str, Any]] = None
        metadata_path = self.models_dir / "metadata.json"
        if metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except Exception:
                metadata = None

        test_metrics: Optional[Dict[str, Any]] = None
        if self.metrics_path.exists():
            try:
                test_metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            except Exception:
                test_metrics = None

        return SystemStatus(
            snapshot_exists=snapshot_exists,
            snapshot_file=snapshot_file,
            snapshot_time_utc=snapshot_time_utc,
            snapshot_age_minutes=snapshot_age_minutes,
            kyiv_alerts_count=kyiv_alerts_count,
            kyiv_active_now=kyiv_active_now,
            kyiv_latest_event_kyiv=kyiv_latest_event_kyiv,
            volunteer_exists=volunteer_exists,
            volunteer_file=volunteer_file,
            volunteer_rows_count=volunteer_rows_count,
            volunteer_latest_event_utc=volunteer_latest_event_utc,
            volunteer_age_hours=volunteer_age_hours,
            models_ready=models_ready,
            onset_model_path=str(self.models_dir / ONSET_FILE),
            missing_models=missing_models,
            metadata=metadata,
            test_metrics=test_metrics,
            display_timezone=tz_label,
            kyiv_latest_event_display=kyiv_latest_event_display,
        )

    def history(
        self,
        limit: int = 10,
        refresh: bool = False,
        offline: bool = False,
        now_utc: Optional[datetime] = None,
        tz: Optional[Union[str, tzinfo]] = None,
    ) -> Dict[str, Any]:
        """Return recent Kyiv alerts and neighbor oblast starts."""
        tz_obj, tz_label = self._resolve_tz(tz)
        ref_now = _to_utc_datetime(now_utc)
        ref_ts = pd.Timestamp(ref_now)
        snapshot_path = get_latest_snapshot(self.snapshots_dir)

        if refresh and not offline:
            try:
                snapshot_path = fetch_kyiv_digital_snapshot(self.snapshots_dir, force_fetch=True)
                fetch_volunteer_dataset(self.volunteer_path, force_fetch=True)
            except Exception as exc:
                raise DataSyncError(
                    f"Не вдалося оновити дані для історії: {exc}",
                    hint="Спробуйте з `--offline`, щоб переглянути локальний кеш.",
                ) from exc
        elif snapshot_path is None:
            if offline:
                raise DataStaleError(
                    "Немає локального знімка Kyiv Digital для перегляду історії.",
                    hint="Виконайте `./kyiv-forecast sync` або приберіть `--offline`.",
                )
            try:
                snapshot_path, _ = sync_datasets(
                    snapshots_dir=self.snapshots_dir,
                    volunteer_path=self.volunteer_path,
                    force_fetch=False,
                )
            except Exception as exc:
                raise DataSyncError(
                    f"Не вдалося завантажити дані: {exc}",
                    hint="Перевірте інтернет-з'єднання.",
                ) from exc

        alerts_df = parse_kyiv_digital_html(snapshot_path)
        snap_dt = parse_snapshot_timestamp(snapshot_path)

        recent_kyiv: List[RecentAlertItem] = []
        for _, row in alerts_df.tail(max(1, limit)).iloc[::-1].iterrows():
            st = row["started_at"]
            fin = row["finished_at"]
            is_ongoing = bool(pd.isna(fin))
            recent_kyiv.append(
                RecentAlertItem(
                    started_at_utc=st.isoformat(),
                    started_at_kyiv=st.tz_convert(KYIV_TZ).strftime("%Y-%m-%d %H:%M"),
                    finished_at_utc=None if is_ongoing else fin.isoformat(),
                    finished_at_kyiv=None if is_ongoing else fin.tz_convert(KYIV_TZ).strftime("%Y-%m-%d %H:%M"),
                    duration_minutes=None if is_ongoing else round(float(row["duration_minutes"]), 1),
                    is_ongoing=is_ongoing,
                    started_at_display=st.tz_convert(tz_obj).strftime("%Y-%m-%d %H:%M"),
                    finished_at_display=(
                        None if is_ongoing else fin.tz_convert(tz_obj).strftime("%Y-%m-%d %H:%M")
                    ),
                )
            )

        neighbor_items: List[NeighborStartItem] = []
        vol_latest: Optional[str] = None
        if self.volunteer_path.exists():
            neigh_df = parse_volunteer_neighbor_starts(self.volunteer_path)
            if not neigh_df.empty:
                vol_latest = neigh_df["started_at"].max().isoformat()
                recent_6h = neigh_df[neigh_df["started_at"] >= ref_ts - pd.Timedelta(hours=6)]
                subset = recent_6h if not recent_6h.empty else neigh_df.tail(limit)
                for _, row in subset.iloc[::-1].head(limit).iterrows():
                    st = row["started_at"]
                    neighbor_items.append(
                        NeighborStartItem(
                            region=str(row["region"]),
                            started_at_kyiv=st.tz_convert(KYIV_TZ).strftime("%Y-%m-%d %H:%M"),
                            started_at_utc=st.isoformat(),
                            minutes_ago=max(0.0, (ref_ts - st).total_seconds() / 60.0),
                            started_at_display=st.tz_convert(tz_obj).strftime("%Y-%m-%d %H:%M"),
                        )
                    )

        return {
            "display_timezone": tz_label,
            "snapshot_file": str(snapshot_path),
            "snapshot_time_utc": snap_dt.isoformat(),
            "volunteer_latest_event_utc": vol_latest,
            "kyiv_alerts": [asdict(item) for item in recent_kyiv],
            "neighbor_starts": [asdict(item) for item in neighbor_items],
        }

    def _model_warnings(
        self, t_utc: pd.Timestamp, ref_ts: pd.Timestamp, tz_obj: tzinfo, own_model: bool
    ) -> List[str]:
        """Check that the trained files fit this code, this machine and this moment T."""
        path = self.models_dir / "metadata.json"
        if own_model or not path.exists():
            return []
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return ["Файл metadata.json пошкоджено: невідомо, коли навчено моделі."]

        if meta.get("model_schema") != MODEL_SCHEMA:
            raise ModelNotReadyError(
                "Моделі навчено старішою версією програми.",
                hint="Перенавчіть їх командою `./kyiv-forecast train`.",
            )
        out: List[str] = []
        trained_with = meta.get("library_versions", {})
        changed = [f"{k} {trained_with[k]} → {v}" for k, v in library_versions().items() if trained_with.get(k, v) != v]
        if changed:
            out.append(f"Бібліотеки змінилися після навчання ({', '.join(changed)}). Краще перенавчити моделі.")

        until_raw = meta.get("served_trained_until")
        if until_raw:
            until = pd.Timestamp(until_raw)
            age_days = (ref_ts - until).total_seconds() / 86400.0
            if age_days > MODEL_MAX_AGE_DAYS:
                out.append(f"Моделі навчено на даних {age_days:.0f}-денної давності. Запустіть `./kyiv-forecast train`.")
            if t_utc < until:
                out.append(
                    f"Модель уже бачила цей момент під час навчання (до "
                    f"{until.tz_convert(tz_obj).strftime('%Y-%m-%d %H:%M')}), тому це не чесна перевірка точності."
                )
        return out

    def predict(
        self,
        timestamp: Union[None, str, datetime, pd.Timestamp] = None,
        auto_refresh: bool = True,
        force_refresh: bool = False,
        offline: bool = False,
        model_path: Optional[Union[str, Path]] = None,
        now_utc: Optional[datetime] = None,
        tz: Optional[Union[str, tzinfo]] = None,
    ) -> ForecastResult:
        """Produce strictly causal [T, T+1h) forecast with freshness and staleness checks."""
        tz_obj, tz_label = self._resolve_tz(tz)
        ref_now = _to_utc_datetime(now_utc)
        ref_ts = pd.Timestamp(ref_now)
        t_utc = parse_user_timestamp(timestamp, now_utc=ref_now, tz=tz_obj)

        if t_utc > ref_ts + pd.Timedelta(minutes=1):
            raise FutureTimestampError(
                f"Момент T ({t_utc.tz_convert(tz_obj).strftime('%Y-%m-%d %H:%M %Z')}) ще не настав.",
                hint="Вкажіть поточний або минулий момент часу (наприклад 'now', '18:00' або '-2h').",
            )

        onset_path = Path(model_path) if model_path is not None else (self.models_dir / ONSET_FILE)
        if not onset_path.exists():
            raise ModelNotReadyError(
                f"Навчену модель не знайдено: {onset_path}",
                hint="Спочатку навчіть моделі командою `./kyiv-forecast train`.",
            )

        cont_path = self.models_dir / CONTINUATION_FILE
        warnings = self._model_warnings(t_utc, ref_ts, tz_obj, own_model=model_path is not None)
        snapshot_path = get_latest_snapshot(self.snapshots_dir)
        snap_ts = pd.Timestamp(parse_snapshot_timestamp(snapshot_path)) if snapshot_path else None

        if offline:
            if snapshot_path is None or snap_ts is None:
                raise DataStaleError(
                    "Локальний знімок Kyiv Digital відсутній (режим --offline).",
                    hint="Запустіть без --offline або виконайте `./kyiv-forecast sync`.",
                )
            if t_utc > snap_ts + pd.Timedelta(minutes=5):
                raise DataStaleError(
                    (
                        f"Локальний знімок Kyiv Digital ({snap_ts.strftime('%Y-%m-%d %H:%M UTC')}) "
                        f"застарів для моменту T ({t_utc.strftime('%Y-%m-%d %H:%M UTC')})."
                    ),
                    hint="Приберіть `--offline` або оновіть кеш командою `./kyiv-forecast sync -f`.",
                )
            if not self.volunteer_path.exists():
                raise DataStaleError(
                    "Локальний файл сусідніх областей (volunteer_data_uk.csv) відсутній.",
                    hint="Виконайте `./kyiv-forecast sync` з доступом до мережі.",
                )
        elif force_refresh:
            try:
                snapshot_path = fetch_kyiv_digital_snapshot(self.snapshots_dir, force_fetch=True)
                fetch_volunteer_dataset(self.volunteer_path, force_fetch=True)
                snap_ts = pd.Timestamp(parse_snapshot_timestamp(snapshot_path))
            except Exception as exc:
                raise DataSyncError(
                    f"Не вдалося оновити дані з джерел: {exc}",
                    hint="Перевірте мережу або використайте `--offline` для кешованих даних.",
                ) from exc
        elif auto_refresh:
            need_kyiv = (
                snapshot_path is None
                or snap_ts is None
                or t_utc > snap_ts
                or (
                    (ref_ts - t_utc) < pd.Timedelta(minutes=15)
                    and (ref_ts - snap_ts) > pd.Timedelta(minutes=10)
                )
            )
            if need_kyiv:
                try:
                    snapshot_path = fetch_kyiv_digital_snapshot(self.snapshots_dir, force_fetch=True)
                    snap_ts = pd.Timestamp(parse_snapshot_timestamp(snapshot_path))
                except Exception as exc:
                    if snapshot_path is not None and snap_ts is not None and t_utc <= snap_ts + pd.Timedelta(minutes=5):
                        warnings.append(
                            f"Не вдалося оновити Kyiv Digital ({exc}); використано локальний знімок."
                        )
                    else:
                        raise DataStaleError(
                            f"Не вдалося отримати актуальний знімок Kyiv Digital для моменту T: {exc}",
                            hint="Перевірте інтернет або вкажіть історичний `--timestamp` до дати останнього знімка.",
                        ) from exc

            vol_stale = True
            if self.volunteer_path.exists():
                vol_mtime = datetime.fromtimestamp(self.volunteer_path.stat().st_mtime, tz=UTC_TZ)
                vol_stale = (ref_now - t_utc) < pd.Timedelta(hours=24) and (
                    (ref_now - vol_mtime).total_seconds() > 6 * 3600
                )
            if not self.volunteer_path.exists() or vol_stale:
                try:
                    fetch_volunteer_dataset(self.volunteer_path, force_fetch=True)
                except Exception:
                    if self.volunteer_path.exists():
                        warnings.append(
                            "Не вдалося оновити дані сусідніх областей (GitHub); використано локальний кеш."
                        )
                    else:
                        raise DataSyncError(
                            "Не вдалося завантажити volunteer_data_uk.csv і локальний кеш відсутній.",
                            hint="Перевірте доступ до GitHub або виконайте `./kyiv-forecast sync`.",
                        )
        else:
            if snapshot_path is None or snap_ts is None or t_utc > snap_ts + pd.Timedelta(minutes=5):
                raise DataStaleError(
                    "Немає актуального знімка Kyiv Digital для заданого T.",
                    hint="Увімкніть оновлення або виконайте `./kyiv-forecast sync`.",
                )
            if not self.volunteer_path.exists():
                raise DataStaleError(
                    "Файл volunteer_data_uk.csv відсутній.",
                    hint="Виконайте `./kyiv-forecast sync`.",
                )

        assert snapshot_path is not None and snap_ts is not None

        alerts_df = parse_kyiv_digital_html(snapshot_path)
        neighbor_alerts_df = parse_volunteer_neighbor_alerts(self.volunteer_path)
        neighbor_df = neighbor_alerts_df[["region", "started_at"]]

        if t_utc > snap_ts + pd.Timedelta(minutes=5):
            raise DataStaleError(
                (
                    f"Знімок Kyiv Digital ({snap_ts.strftime('%Y-%m-%d %H:%M UTC')}) "
                    f"старіший за момент T ({t_utc.strftime('%Y-%m-%d %H:%M UTC')})."
                ),
                hint="Оновіть дані (`./kyiv-forecast sync -f`) або виберіть раніший timestamp.",
            )

        if t_utc > snap_ts:
            gap_min = (t_utc - snap_ts).total_seconds() / 60.0
            warnings.append(
                f"Знімок Kyiv Digital на {gap_min:.0f} хв старіший за T: "
                f"тривога, оголошена в цьому проміжку, не врахована."
            )

        vol_latest_ts: Optional[pd.Timestamp] = None
        if not neighbor_df.empty:
            vol_latest_ts = neighbor_df["started_at"].max()
        vol_cutoff = volunteer_dataset_cutoff(self.volunteer_path)
        if vol_cutoff is None:
            vol_cutoff = vol_latest_ts
        neighbor_lag_h = (
            max(0.0, (t_utc - vol_cutoff).total_seconds() / 3600.0) if vol_cutoff is not None else None
        )
        feats_dict = extract_single_timestamp_features(t_utc, alerts_df, neighbor_df)
        X_single = pd.DataFrame([feats_dict])
        is_active = bool(feats_dict["kyiv_is_active_at_T"])

        onset_model = _load_model(onset_path)
        prob_lgbm = float(onset_model.predict_proba(X_single)[0])
        prob_raw = float(onset_model.predict_proba_raw(X_single)[0]) if hasattr(onset_model, "predict_proba_raw") else prob_lgbm

        clim_path = self.models_dir / CLIMATOLOGY_FILE
        rclim_path = self.models_dir / ROLLING_FILE
        pers_path = self.models_dir / PERSISTENCE_FILE
        prob_clim = float(_load_model(clim_path).predict_proba(X_single)[0]) if clim_path.exists() else 0.14
        prob_pers = float(_load_model(pers_path).predict_proba(X_single)[0]) if pers_path.exists() else 0.50

        if rclim_path.exists():
            prob_rclim = float(_load_model(rclim_path).predict_proba(X_single)[0])
        else:
            prob_rclim = 1.0 - 1e-6 if is_active else float(feats_dict["kyiv_onset_rate_14d"])

        cont_prob_1h: Optional[float] = None
        all_clear_prob_1h: Optional[float] = None
        if is_active and cont_path.exists():
            cont_model = _load_model(cont_path)
            cont_prob_1h = float(cont_model.predict_proba(X_single)[0])
            all_clear_prob_1h = float(max(0.0, min(1.0, 1.0 - cont_prob_1h)))

        active_dur = float(feats_dict["kyiv_active_duration_min_at_T"])
        hours_since_end = float(feats_dict["kyiv_hours_since_last_end"])
        minutes_last_24h = float(feats_dict["kyiv_minutes_last_24h"])
        warnings.extend(_content_warnings(is_active, active_dur, hours_since_end, alerts_df, t_utc))

        known_alerts = alerts_df[alerts_df["started_at"] <= t_utc]
        active_started_kyiv: Optional[str] = None
        active_started_display: Optional[str] = None
        if is_active and not known_alerts.empty:
            act_cands = known_alerts[
                known_alerts["finished_at"].isna() | (known_alerts["finished_at"] > t_utc)
            ]
            if not act_cands.empty:
                latest_started_ts = act_cands.sort_values("started_at").iloc[-1]["started_at"]
                active_started_kyiv = latest_started_ts.tz_convert(KYIV_TZ).strftime("%Y-%m-%d %H:%M")
                active_started_display = latest_started_ts.tz_convert(tz_obj).strftime("%Y-%m-%d %H:%M")

        last_closed_dur_min = 0.0
        if not known_alerts.empty:
            closed = known_alerts[known_alerts["finished_at"] <= t_utc]
            if not closed.empty:
                last_row = closed.sort_values(["finished_at", "started_at"]).iloc[-1]
                last_closed_dur_min = float(
                    (last_row["finished_at"] - last_row["started_at"]).total_seconds() / 60.0
                )

        recent_starts_3h: List[NeighborStartItem] = []
        active_neighbors_now: List[NeighborStartItem] = []
        if not neighbor_alerts_df.empty:
            mask_3h = (neighbor_alerts_df["started_at"] >= t_utc - pd.Timedelta(hours=3)) & (
                neighbor_alerts_df["started_at"] < t_utc
            )
            for _, row in (
                neighbor_alerts_df.loc[mask_3h].sort_values("started_at", ascending=False).iterrows()
            ):
                st = row["started_at"]
                recent_starts_3h.append(
                    NeighborStartItem(
                        region=str(row["region"]),
                        started_at_kyiv=st.tz_convert(KYIV_TZ).strftime("%H:%M"),
                        started_at_utc=st.isoformat(),
                        minutes_ago=max(0.0, (t_utc - st).total_seconds() / 60.0),
                        started_at_display=st.tz_convert(tz_obj).strftime("%H:%M"),
                    )
                )

            act_neigh_mask = (
                (~neighbor_alerts_df["naive"].astype(bool))
                & (neighbor_alerts_df["started_at"] <= t_utc)
                & (neighbor_alerts_df["finished_at"] > t_utc)
            )
            if act_neigh_mask.any():
                act_rows = (
                    neighbor_alerts_df.loc[act_neigh_mask]
                    .sort_values("started_at", ascending=False)
                    .drop_duplicates(subset=["region"], keep="first")
                )
                for _, row in act_rows.iterrows():
                    st = row["started_at"]
                    active_neighbors_now.append(
                        NeighborStartItem(
                            region=str(row["region"]),
                            started_at_kyiv=st.tz_convert(KYIV_TZ).strftime("%H:%M"),
                            started_at_utc=st.isoformat(),
                            minutes_ago=max(0.0, (t_utc - st).total_seconds() / 60.0),
                            started_at_display=st.tz_convert(tz_obj).strftime("%H:%M"),
                        )
                    )

        risk_code, risk_label = _classify_risk(is_active, prob_lgbm)
        t_kyiv = t_utc.tz_convert(KYIV_TZ)
        t_next_utc = t_utc + pd.Timedelta(hours=1)
        t_next_kyiv = t_kyiv + pd.Timedelta(hours=1)
        t_disp = t_utc.tz_convert(tz_obj)
        t_next_disp = t_next_utc.tz_convert(tz_obj)

        snap_age_min = max(0.0, (ref_ts - snap_ts).total_seconds() / 60.0)

        return ForecastResult(
            moment_t_utc=t_utc,
            moment_t_kyiv=t_kyiv,
            window_end_utc=t_next_utc,
            window_end_kyiv=t_next_kyiv,
            prob_calibrated=prob_lgbm,
            prob_raw=prob_raw,
            prob_persistence=prob_pers,
            prob_climatology=prob_clim,
            prob_rolling_climatology=prob_rclim,
            risk_code=risk_code,
            risk_label=risk_label,
            kyiv_status=KyivStatusInfo(
                is_active=is_active,
                active_started_at_kyiv=active_started_kyiv,
                active_duration_min=active_dur,
                hours_since_last_end=hours_since_end,
                last_closed_duration_min=last_closed_dur_min,
                minutes_last_24h=minutes_last_24h,
                active_started_at_display=active_started_display,
            ),
            neighbor_activity=NeighborActivityInfo(
                starts_last_1h=int(feats_dict["neighbor_starts_last_1h"]),
                starts_last_3h=int(feats_dict["neighbor_starts_last_3h"]),
                starts_last_6h=int(feats_dict["neighbor_starts_last_6h"]),
                kyiv_oblast_starts_last_1h=int(feats_dict["kyiv_oblast_starts_last_1h"]),
                east_corridor_decay_12h=float(feats_dict["east_corridor_decay_12h"]),
                recent_starts_3h=recent_starts_3h,
                active_neighbors_now=active_neighbors_now,
            ),
            freshness=FreshnessInfo(
                snapshot_file=str(snapshot_path),
                snapshot_time_utc=snap_ts.isoformat(),
                snapshot_age_minutes=snap_age_min,
                volunteer_latest_event_utc=vol_latest_ts.isoformat() if vol_latest_ts is not None else None,
                warnings=warnings,
                volunteer_cutoff_utc=vol_cutoff.isoformat() if vol_cutoff is not None else None,
                neighbor_data_lag_hours=neighbor_lag_h,
            ),
            continuation_prob_1h=cont_prob_1h,
            all_clear_prob_1h=all_clear_prob_1h,
            warnings=warnings,
            display_tz=tz_label,
            moment_t_display=t_disp,
            window_end_display=t_next_disp,
        )
