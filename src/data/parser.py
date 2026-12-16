"""Parsers for Kyiv Digital alerts and volunteer regional datasets."""

from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import re
from typing import List, Optional, Union
import zoneinfo
from bs4 import BeautifulSoup
import numpy as np
import pandas as pd

from src.data.fetcher import parse_snapshot_timestamp

logger = logging.getLogger(__name__)

KYIV_TZ = zoneinfo.ZoneInfo("Europe/Kyiv")
UTC_TZ = timezone.utc

NEIGHBOR_REGIONS: List[str] = [
    "Київська область",
    "Чернігівська область",
    "Сумська область",
    "Полтавська область",
    "Черкаська область",
    "Житомирська область",
]

MAX_UNREADABLE_ROWS_SHARE = 0.01

_TIME_REGEX = re.compile(r"(\d{2}):(\d{2})\s+(\d{2})\.(\d{2})\.(\d{2})")
_DAYS_REGEX = re.compile(r"(\d+)\s*(?:дн\w*|день|доб\w*|діб)")
_HOURS_REGEX = re.compile(r"(\d+)\s*год\w*")
_MINS_REGEX = re.compile(r"(\d+)\s*хв\w*")
_SECS_REGEX = re.compile(r"(\d+)\s*сек\w*")


def _parse_kd_duration_seconds(text: str) -> Optional[float]:
    """Parse Ukrainian duration string from Kyiv Digital HTML into seconds."""
    if not text:
        return None
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    if not normalized:
        return None

    total = 0.0
    matched = False
    for regex, mult in (
        (_DAYS_REGEX, 86400.0),
        (_HOURS_REGEX, 3600.0),
        (_MINS_REGEX, 60.0),
        (_SECS_REGEX, 1.0),
    ):
        for m in regex.finditer(normalized):
            total += int(m.group(1)) * mult
            matched = True

    return total if matched else None


def _resolve_kyiv_utc(
    dt_naive: datetime,
    min_utc: Optional[datetime] = None,
    start_utc: Optional[datetime] = None,
    expected_dur_sec: Optional[float] = None,
) -> datetime:
    """Resolve naive Europe/Kyiv wall-clock datetime to UTC, handling DST folds."""
    u0 = dt_naive.replace(tzinfo=KYIV_TZ, fold=0).astimezone(UTC_TZ)
    u1 = dt_naive.replace(tzinfo=KYIV_TZ, fold=1).astimezone(UTC_TZ)
    if u0 == u1:
        return u0

    if start_utc is not None and expected_dur_sec is not None:
        candidates = [u for u in (u0, u1) if u >= start_utc]
        if not candidates:
            candidates = [u1]
        return min(
            candidates,
            key=lambda u: abs((u - start_utc).total_seconds() - expected_dur_sec),
        )

    if min_utc is not None and u0 < min_utc <= u1:
        return u1

    return u0


def _is_existing_file_path(html_source: Union[str, Path]) -> bool:
    """Safely test whether html_source refers to an existing file path."""
    if isinstance(html_source, Path):
        return True
    if not isinstance(html_source, str):
        return False
    if len(html_source) >= 240 or "\n" in html_source or "<" in html_source:
        return False
    try:
        return Path(html_source).exists()
    except OSError:
        return False


def parse_kyiv_digital_html(html_source: Union[str, Path]) -> pd.DataFrame:
    """Parse Kyiv Digital HTML into a structured DataFrame of alert intervals in UTC.

    Columns returned:
        started_at: datetime64[ns, UTC]
        finished_at: datetime64[ns, UTC] (NaT if ongoing)
        duration_minutes: float (np.nan if ongoing)

    Sorted strictly ascending by started_at.
    When loaded from a snapshot file, stores ``df.attrs["snapshot_time_utc"]``.
    """
    snapshot_ts: Optional[datetime] = None
    if _is_existing_file_path(html_source):
        path_obj = Path(html_source)
        html_content = path_obj.read_text(encoding="utf-8")
        snapshot_ts = parse_snapshot_timestamp(path_obj)
    else:
        html_content = str(html_source)

    soup = BeautifulSoup(html_content, "html.parser")
    table = soup.find("table")
    if not table:
        raise ValueError("No table found in Kyiv Digital HTML.")

    rows = table.find_all("tr")
    raw_events = []
    skipped = 0

    # Table rows format:
    # <td>17:45 12.10.26</td> <td>🟢 Відбій тривоги</td> <td> 7 хвилин </td>
    # <td>17:38 12.10.26</td> <td>🔴 Повітряна тривога!</td> <td></td>
    for tr in rows:
        tds = tr.find_all("td")
        if len(tds) < 2:  # header or spacer row
            continue
        time_text = tds[0].get_text(strip=True)
        type_text = tds[1].get_text(strip=True)
        dur_text = tds[2].get_text(strip=True) if len(tds) >= 3 else ""

        m = _TIME_REGEX.match(time_text)
        is_start = "Повітряна тривога" in type_text
        is_end = "Відбій" in type_text
        if not m or not (is_start or is_end):
            skipped += 1
            continue
        hh, mm, dd, month, yy = map(int, m.groups())
        year = 2000 + yy
        dt_naive = datetime(year, month, dd, hh, mm)

        raw_events.append(
            {
                "dt_naive": dt_naive,
                "is_start": is_start,
                "is_end": is_end,
                "dur_sec": _parse_kd_duration_seconds(dur_text),
            }
        )

    # A changed page must fail loudly: half-read history would look like quiet weeks.
    if skipped > MAX_UNREADABLE_ROWS_SHARE * (skipped + len(raw_events)):
        raise ValueError(
            f"Kyiv Digital page format has changed: {skipped} of {skipped + len(raw_events)} rows are unreadable."
        )

    # Rows in HTML are in reverse chronological order (newest first).
    # Reverse to process chronologically:
    events_chrono = list(reversed(raw_events))

    intervals = []
    current_start_utc: Optional[datetime] = None
    last_event_utc: Optional[datetime] = None

    for ev in events_chrono:
        if ev["is_start"]:
            start_utc = _resolve_kyiv_utc(ev["dt_naive"], min_utc=last_event_utc)
            if current_start_utc is not None:
                if start_utc <= current_start_utc:
                    # Skip duplicate consecutive start at the same or earlier minute
                    continue
                # Previous start was not closed by an explicit all-clear.
                # Cap at min(next_start, current_start + 4h) to avoid multi-month span.
                cap_end = min(start_utc, current_start_utc + timedelta(hours=4))
                dur = (cap_end - current_start_utc).total_seconds() / 60.0
                intervals.append(
                    {
                        "started_at": current_start_utc,
                        "finished_at": cap_end,
                        "duration_minutes": dur,
                    }
                )
            current_start_utc = start_utc
            last_event_utc = start_utc
        elif ev["is_end"]:
            if current_start_utc is not None:
                end_utc = _resolve_kyiv_utc(
                    ev["dt_naive"],
                    min_utc=current_start_utc,
                    start_utc=current_start_utc,
                    expected_dur_sec=ev["dur_sec"],
                )
                if end_utc < current_start_utc:
                    logger.warning("All-clear %s is earlier than its start %s.", end_utc, current_start_utc)
                if end_utc <= current_start_utc:
                    # Sub-minute alert where HTML start and all-clear share the same HH:MM
                    sub_sec = (
                        ev["dur_sec"]
                        if (ev["dur_sec"] is not None and 0.0 < ev["dur_sec"] < 120.0)
                        else 30.0
                    )
                    end_utc = current_start_utc + timedelta(seconds=sub_sec)

                dur = (end_utc - current_start_utc).total_seconds() / 60.0
                intervals.append(
                    {
                        "started_at": current_start_utc,
                        "finished_at": end_utc,
                        "duration_minutes": dur,
                    }
                )
                last_event_utc = end_utc
                current_start_utc = None

    # If the alert is currently active at the newest moment:
    if current_start_utc is not None:
        intervals.append(
            {
                "started_at": current_start_utc,
                "finished_at": pd.NaT,
                "duration_minutes": float("nan"),
            }
        )

    if not intervals:
        df = pd.DataFrame(columns=["started_at", "finished_at", "duration_minutes"])
        df["started_at"] = pd.to_datetime(df["started_at"], utc=True).dt.as_unit("ns")
        df["finished_at"] = pd.to_datetime(df["finished_at"], utc=True).dt.as_unit("ns")
        df["duration_minutes"] = df["duration_minutes"].astype(float)
    else:
        df = pd.DataFrame(intervals)
        df["started_at"] = pd.to_datetime(df["started_at"], utc=True).dt.as_unit("ns")
        df["finished_at"] = pd.to_datetime(df["finished_at"], utc=True).dt.as_unit("ns")
        df["duration_minutes"] = df["duration_minutes"].astype(float)
        df = df.sort_values("started_at").reset_index(drop=True)

    if snapshot_ts is not None:
        df.attrs["snapshot_time_utc"] = pd.Timestamp(snapshot_ts).as_unit("ns")

    return df


_TRUE_STRINGS = {"true", "1", "yes", "t", "y"}
_FALSE_STRINGS = {"false", "0", "no", "f", "n"}


def _coerce_bool_series(series: pd.Series, default: bool = True) -> pd.Series:
    """Map bools / 0-1 / 'True'-'false' strings to bool; unknown or missing values -> default."""
    def _one(v) -> bool:
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return default
        if isinstance(v, (int, np.integer, float)):
            return bool(v)
        txt = str(v).strip().lower()
        if txt in _TRUE_STRINGS:
            return True
        if txt in _FALSE_STRINGS:
            return False
        return default

    return series.map(_one).astype(bool)


def volunteer_dataset_cutoff(csv_source: Union[str, Path, pd.DataFrame]) -> Optional[pd.Timestamp]:
    """Latest event timestamp across ALL regions of the volunteer dataset.

    Frontline oblasts produce events almost continuously, so this approximates the moment
    up to which the dataset is complete (its publication cutoff), unlike the latest
    neighbor-only start, which is also small during genuinely quiet periods.
    """
    if isinstance(csv_source, pd.DataFrame):
        df = csv_source
    else:
        df = pd.read_csv(csv_source, usecols=lambda c: c in {"started_at", "finished_at", "naive"})
    if df.empty or "started_at" not in df.columns:
        return None
    latest = pd.to_datetime(df["started_at"], utc=True, errors="coerce").max()
    if "finished_at" in df.columns:
        fin = pd.to_datetime(df["finished_at"], utc=True, errors="coerce")
        if "naive" in df.columns:
            fin = fin.where(~_coerce_bool_series(df["naive"], default=True))
        fin_max = fin.max()
        if not pd.isna(fin_max) and (pd.isna(latest) or fin_max > latest):
            latest = fin_max
    return None if pd.isna(latest) else pd.Timestamp(latest)


def parse_volunteer_neighbor_starts(
    csv_source: Union[str, Path, pd.DataFrame],
    regions: List[str] = NEIGHBOR_REGIONS,
) -> pd.DataFrame:
    """Parse volunteer dataset to extract alert start timestamps for neighbor regions.

    Discards finished_at and naive flags to avoid fabricated duration artifacts.
    Returns:
        region: str
        started_at: datetime64[ns, UTC]
    Sorted ascending by started_at.
    """
    if isinstance(csv_source, pd.DataFrame):
        df = csv_source.copy()
    else:
        df = pd.read_csv(csv_source, usecols=["region", "started_at"])
        absent = [r for r in regions if r not in set(df["region"])]
        if absent:
            logger.warning("Regions missing from the volunteer dataset (renamed?): %s", ", ".join(absent))

    # Filter to requested neighbor regions
    df = df[df["region"].isin(regions)].copy()
    df["started_at"] = pd.to_datetime(df["started_at"], utc=True).dt.as_unit("ns")
    df = df[["region", "started_at"]].dropna(subset=["started_at"])
    df = df.sort_values("started_at").reset_index(drop=True)
    return df


def parse_volunteer_neighbor_alerts(
    csv_source: Union[str, Path, pd.DataFrame],
    regions: List[str] = NEIGHBOR_REGIONS,
) -> pd.DataFrame:
    """Parse volunteer dataset with verified non-naive end times for neighbor regions.

    Masks synthetic +30m ``finished_at`` values to NaT whenever ``naive == True``
    so fabricated durations never pollute active-state inspection.
    Returns columns: ``region``, ``started_at``, ``finished_at``, ``naive``.
    """
    cols_keep = {"region", "started_at", "finished_at", "naive"}
    if isinstance(csv_source, pd.DataFrame):
        df = csv_source.copy()
    else:
        df = pd.read_csv(csv_source, usecols=lambda c: c in cols_keep)

    if "finished_at" not in df.columns:
        df["finished_at"] = pd.NaT
    if "naive" not in df.columns:
        df["naive"] = True

    df = df[df["region"].isin(regions)].copy()
    if df.empty:
        empty = pd.DataFrame(columns=["region", "started_at", "finished_at", "naive"])
        empty["started_at"] = pd.to_datetime(empty["started_at"], utc=True).dt.as_unit("ns")
        empty["finished_at"] = pd.to_datetime(empty["finished_at"], utc=True).dt.as_unit("ns")
        empty["naive"] = empty["naive"].astype(bool)
        return empty

    df["started_at"] = pd.to_datetime(df["started_at"], utc=True).dt.as_unit("ns")
    df["finished_at"] = pd.to_datetime(df["finished_at"], utc=True).dt.as_unit("ns")
    df["naive"] = _coerce_bool_series(df["naive"], default=True)
    df.loc[df["naive"], "finished_at"] = pd.NaT

    df = df[["region", "started_at", "finished_at", "naive"]].dropna(subset=["started_at"])
    df = df.sort_values("started_at").reset_index(drop=True)
    return df
