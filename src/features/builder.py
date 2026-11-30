"""Feature extraction pipeline for Kyiv air alert forecasting.

All features are strictly causal: at forecast step T, only information
with timestamp <= T is observed or used.
"""

from datetime import timezone
from typing import Dict, Tuple
import zoneinfo
import numpy as np
import pandas as pd

from src.data.parser import NEIGHBOR_REGIONS

KYIV_TZ = zoneinfo.ZoneInfo("Europe/Kyiv")
UTC_TZ = timezone.utc
CAP_HOURS_SINCE_EVENT = 720.0  # 30 days cap for elapsed hours when no event yet
MAX_DECAY_ALERT_DUR_MIN = 360.0  # 6h cap on historical closed alert echo
EAST_CORRIDOR_REGIONS = (
    "Чернігівська область",
    "Сумська область",
    "Полтавська область",
)
WEST_SOUTH_REGIONS = (
    "Черкаська область",
    "Житомирська область",
)
ONSET_PRIOR_WINDOW_HOURS = 336  # 14 days
ONSET_PRIOR_SMOOTH_HOURS = 24.0
ONSET_PRIOR_DEFAULT = 0.058

_NS_PER_MIN = 60_000_000_000.0
_NS_PER_HOUR = 3_600_000_000_000
_FAR_FUTURE = pd.Timestamp("2100-01-01", tz="UTC")

FEATURE_COLUMNS = [
    "kyiv_is_active_at_T",
    "kyiv_active_duration_min_at_T",
    "kyiv_hours_since_last_start",
    "kyiv_hours_since_last_end",
    "kyiv_minutes_last_1h",
    "kyiv_minutes_last_3h",
    "kyiv_minutes_last_6h",
    "kyiv_minutes_last_12h",
    "kyiv_minutes_last_24h",
    "neighbor_starts_last_1h",
    "neighbor_starts_last_3h",
    "neighbor_starts_last_6h",
    "kyiv_oblast_starts_last_1h",
    "kyiv_oblast_starts_last_3h",
    "neighbor_hours_since_last_start",
    "hour_of_day_kyiv",
    "hour_sin",
    "hour_cos",
    "day_of_week_kyiv",
    "is_weekend_kyiv",
    "kyiv_duration_decay_48h",
    "east_corridor_decay_12h",
    "kyiv_last_alert_dur_decay",
    "kyiv_oblast_hours_since_last_start",
    "east_corridor_hours_since_last_start",
    "west_south_starts_last_3h",
    "neighbor_distinct_regions_3h",
    "kyiv_onset_rate_14d",
]

# Features derived from the volunteer neighbor dataset. When that dataset lags behind T,
# these features are unreliable and the service falls back to Kyiv-only models.
NEIGHBOR_FEATURE_COLUMNS = [
    "neighbor_starts_last_1h",
    "neighbor_starts_last_3h",
    "neighbor_starts_last_6h",
    "kyiv_oblast_starts_last_1h",
    "kyiv_oblast_starts_last_3h",
    "neighbor_hours_since_last_start",
    "east_corridor_decay_12h",
    "kyiv_oblast_hours_since_last_start",
    "east_corridor_hours_since_last_start",
    "west_south_starts_last_3h",
    "neighbor_distinct_regions_3h",
]


def _exp_decay_weights(window_hours: int, halflife_hours: float) -> np.ndarray:
    """Normalized exponential decay weights for hourly lags k = 1..window_hours."""
    lags = np.arange(1, window_hours + 1, dtype=float)
    w = np.power(0.5, (lags - 1.0) / halflife_hours)
    return w / w.sum()


def _ensure_utc(ts: pd.Timestamp) -> pd.Timestamp:
    """Ensure timestamp is timezone-aware in UTC."""
    ts = pd.Timestamp(ts)
    if ts.tz is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _series_to_utc_ns(series: pd.Series, fill_nat: pd.Timestamp = None) -> np.ndarray:
    """Convert a datetime Series to int64 UTC nanoseconds safely under pandas 3+."""
    if len(series) == 0:
        return np.array([], dtype=np.int64)
    dt = pd.to_datetime(series, utc=True)
    if fill_nat is not None:
        dt = dt.fillna(fill_nat)
    return pd.DatetimeIndex(dt).as_unit("ns").asi8


def _hours_since_last_event(events_ns: np.ndarray, grid_ns: np.ndarray) -> np.ndarray:
    """Vectorized elapsed hours (capped at CAP_HOURS_SINCE_EVENT) since most recent event <= T."""
    out = np.full(len(grid_ns), CAP_HOURS_SINCE_EVENT, dtype=float)
    if len(events_ns) == 0 or len(grid_ns) == 0:
        return out
    idx = np.searchsorted(events_ns, grid_ns, side="right")
    has_ev = idx > 0
    if np.any(has_ev):
        out[has_ev] = np.minimum(
            CAP_HOURS_SINCE_EVENT,
            (grid_ns[has_ev] - events_ns[idx[has_ev] - 1]) / float(_NS_PER_HOUR),
        )
    return out


def _merge_alert_intervals(
    starts_ns: np.ndarray,
    ends_ns: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge sorted overlapping alert intervals for exact cumulative duration math."""
    if len(starts_ns) == 0:
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        return empty_i, empty_i, empty_f

    merged_s = []
    merged_e = []
    for s, e in zip(starts_ns, ends_ns):
        if e <= s:
            continue
        if not merged_s or s > merged_e[-1]:
            merged_s.append(int(s))
            merged_e.append(int(e))
        elif e > merged_e[-1]:
            merged_e[-1] = int(e)

    if not merged_s:
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        return empty_i, empty_i, empty_f

    ms = np.array(merged_s, dtype=np.int64)
    me = np.array(merged_e, dtype=np.int64)
    durs_min = (me - ms) / _NS_PER_MIN
    prefix_before = np.zeros(len(ms), dtype=np.float64)
    if len(ms) > 1:
        prefix_before[1:] = np.cumsum(durs_min[:-1])
    return ms, me, prefix_before


def _cumulative_alert_minutes(
    query_ns: np.ndarray,
    m_starts: np.ndarray,
    m_ends: np.ndarray,
    prefix_before: np.ndarray,
) -> np.ndarray:
    """Evaluate total alert minutes strictly before each query timestamp."""
    out = np.zeros(len(query_ns), dtype=np.float64)
    if len(m_starts) == 0 or len(query_ns) == 0:
        return out

    idx = np.searchsorted(m_starts, query_ns, side="right") - 1
    valid = idx >= 0
    if np.any(valid):
        iv = idx[valid]
        qv = query_ns[valid]
        clipped_end = np.minimum(qv, m_ends[iv])
        partial_min = np.maximum(0.0, (clipped_end - m_starts[iv]) / _NS_PER_MIN)
        out[valid] = prefix_before[iv] + partial_min
    return out


def _compute_onset_rate_14d_for_points(
    grid_ns: np.ndarray,
    m_starts: np.ndarray,
    m_ends: np.ndarray,
    prefix_before: np.ndarray,
) -> np.ndarray:
    """Compute causal smoothed 14-day onset rate across retrospective 1h slots <= T."""
    n_points = len(grid_ns)
    if n_points == 0:
        return np.array([], dtype=np.float64)

    if len(m_starts) == 0:
        empty_val = (ONSET_PRIOR_SMOOTH_HOURS * ONSET_PRIOR_DEFAULT) / (
            ONSET_PRIOR_WINDOW_HOURS + ONSET_PRIOR_SMOOTH_HOURS
        )
        return np.full(n_points, empty_val, dtype=np.float64)

    # Fast O(N) raster path when grid is a uniform 1-hour series
    if n_points > 1 and np.all(np.diff(grid_ns) == _NS_PER_HOUR):
        ext_len = n_points + ONSET_PRIOR_WINDOW_HOURS
        ext_ns = (
            grid_ns[0]
            - ONSET_PRIOR_WINDOW_HOURS * _NS_PER_HOUR
            + np.arange(ext_len, dtype=np.int64) * _NS_PER_HOUR
        )
        cum_ext = _cumulative_alert_minutes(ext_ns, m_starts, m_ends, prefix_before)
        slot_starts = ext_ns[:-1]
        slot_mins = cum_ext[1:] - cum_ext[:-1]

        idx = np.searchsorted(m_starts, slot_starts, side="right") - 1
        inactive = np.ones(len(slot_starts), dtype=np.float64)
        valid = idx >= 0
        if np.any(valid):
            inactive[valid] = (m_ends[idx[valid]] <= slot_starts[valid]).astype(np.float64)
        hit = inactive * (slot_mins > 0.0).astype(np.float64)

        cs_inact = np.concatenate([[0.0], np.cumsum(inactive)])
        cs_hit = np.concatenate([[0.0], np.cumsum(hit)])
        w = ONSET_PRIOR_WINDOW_HOURS
        inact_sum = cs_inact[w : w + n_points] - cs_inact[:n_points]
        hit_sum = cs_hit[w : w + n_points] - cs_hit[:n_points]
        return (hit_sum + ONSET_PRIOR_SMOOTH_HOURS * ONSET_PRIOR_DEFAULT) / (
            inact_sum + ONSET_PRIOR_SMOOTH_HOURS
        )

    # General exact path for single timestamps or arbitrary irregular grids
    offsets = np.arange(0, ONSET_PRIOR_WINDOW_HOURS + 1, dtype=np.int64) * _NS_PER_HOUR
    pts = grid_ns[:, None] - offsets[None, :]
    cum_pts = _cumulative_alert_minutes(pts.ravel(), m_starts, m_ends, prefix_before).reshape(
        n_points, ONSET_PRIOR_WINDOW_HOURS + 1
    )
    slot_mins = cum_pts[:, :-1] - cum_pts[:, 1:]
    slot_starts = pts[:, 1:]

    idx = (
        np.searchsorted(m_starts, slot_starts.ravel(), side="right").reshape(
            n_points, ONSET_PRIOR_WINDOW_HOURS
        )
        - 1
    )
    inactive = np.ones_like(slot_mins)
    valid = idx >= 0
    if np.any(valid):
        inactive[valid] = (m_ends[idx[valid]] <= slot_starts[valid]).astype(np.float64)
    hit = inactive * (slot_mins > 0.0).astype(np.float64)

    inact_sum = inactive.sum(axis=1)
    hit_sum = hit.sum(axis=1)
    return (hit_sum + ONSET_PRIOR_SMOOTH_HOURS * ONSET_PRIOR_DEFAULT) / (
        inact_sum + ONSET_PRIOR_SMOOTH_HOURS
    )


def extract_single_timestamp_features(
    t: pd.Timestamp,
    kyiv_alerts: pd.DataFrame,
    neighbor_starts: pd.DataFrame,
) -> Dict[str, float]:
    """Causal feature extractor for a single moment T.

    Strictly masks and discards any data after T:
    - Alerts with started_at > T do not exist.
    - If an alert started <= T and finished > T (or not yet finished),
      it is ongoing at T; its future finished_at is masked.
    - Neighbor starts with started_at > T do not exist for elapsed time,
      and window counts use strict half-open [T - W, T).
    """
    t_utc = _ensure_utc(t)
    t_ns = int(t_utc.as_unit("ns").value)
    t_arr = np.array([t_ns], dtype=np.int64)

    is_active = 0.0
    active_duration_min = 0.0
    hours_since_start = CAP_HOURS_SINCE_EVENT
    hours_since_end = CAP_HOURS_SINCE_EVENT
    last_closed_dur_min = 0.0

    min_1h = 0.0
    min_3h = 0.0
    min_6h = 0.0
    min_12h = 0.0
    min_24h = 0.0
    kyiv_duration_decay_48h = 0.0
    kyiv_onset_rate_14d = float(
        _compute_onset_rate_14d_for_points(
            t_arr,
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float64),
        )[0]
    )

    if not kyiv_alerts.empty:
        starts_utc = pd.to_datetime(kyiv_alerts["started_at"], utc=True)
        known_alerts = kyiv_alerts[starts_utc <= t_utc].copy()
        if not known_alerts.empty:
            known_alerts["started_at"] = pd.to_datetime(known_alerts["started_at"], utc=True)
            known_alerts["finished_at"] = pd.to_datetime(known_alerts["finished_at"], utc=True)
            known_alerts = known_alerts.sort_values("started_at").reset_index(drop=True)

            k_starts_ns = _series_to_utc_ns(known_alerts["started_at"])
            hours_since_start = float(_hours_since_last_event(k_starts_ns, t_arr)[0])

            closed_alerts = known_alerts[known_alerts["finished_at"] <= t_utc]
            if not closed_alerts.empty:
                closed_sorted = closed_alerts.sort_values(["finished_at", "started_at"])
                last_closed_row = closed_sorted.iloc[-1]
                last_end_ns = int(
                    pd.Timestamp(last_closed_row["finished_at"]).tz_convert("UTC").as_unit("ns").value
                )
                last_closed_start_ns = int(
                    pd.Timestamp(last_closed_row["started_at"]).tz_convert("UTC").as_unit("ns").value
                )
                hours_since_end = min(
                    CAP_HOURS_SINCE_EVENT,
                    (t_ns - last_end_ns) / float(_NS_PER_HOUR),
                )
                last_closed_dur_min = (last_end_ns - last_closed_start_ns) / _NS_PER_MIN

            active_candidates = known_alerts[
                known_alerts["finished_at"].isna() | (known_alerts["finished_at"] > t_utc)
            ]
            if not active_candidates.empty:
                is_active = 1.0
                curr_start_ns = int(
                    pd.Timestamp(active_candidates.iloc[-1]["started_at"]).tz_convert("UTC").as_unit("ns").value
                )
                active_duration_min = (t_ns - curr_start_ns) / _NS_PER_MIN

            k_ends_ns = _series_to_utc_ns(known_alerts["finished_at"], fill_nat=_FAR_FUTURE)
            ms, me, prefix_before = _merge_alert_intervals(k_starts_ns, k_ends_ns)
            offsets = np.arange(0, 49, dtype=np.int64) * _NS_PER_HOUR
            q_points = t_ns - offsets
            cum_vals = _cumulative_alert_minutes(q_points, ms, me, prefix_before)
            bins_48 = cum_vals[:-1] - cum_vals[1:]

            min_1h = float(bins_48[0])
            min_3h = float(bins_48[:3].sum())
            min_6h = float(bins_48[:6].sum())
            min_12h = float(bins_48[:12].sum())
            min_24h = float(bins_48[:24].sum())
            kyiv_duration_decay_48h = float(np.dot(bins_48, _exp_decay_weights(48, 12.0)))
            kyiv_onset_rate_14d = float(
                _compute_onset_rate_14d_for_points(t_arr, ms, me, prefix_before)[0]
            )

    # Post-all-clear echo: 0.0 while an alert is active so stale closed raids do not bleed through
    if is_active == 0.0 and last_closed_dur_min > 0.0:
        capped_dur = min(MAX_DECAY_ALERT_DUR_MIN, last_closed_dur_min)
        kyiv_last_alert_dur_decay = capped_dur * float(np.power(0.5, hours_since_end / 6.0))
    else:
        kyiv_last_alert_dur_decay = 0.0

    # Neighbor starts known at T
    neighbor_starts_1h = 0.0
    neighbor_starts_3h = 0.0
    neighbor_starts_6h = 0.0
    kyiv_obl_starts_1h = 0.0
    kyiv_obl_starts_3h = 0.0
    neighbor_hours_since_start = CAP_HOURS_SINCE_EVENT
    east_corridor_decay_12h = 0.0
    kyiv_obl_hours_since_start = CAP_HOURS_SINCE_EVENT
    east_corridor_hours_since_start = CAP_HOURS_SINCE_EVENT
    west_south_starts_3h = 0.0
    neighbor_distinct_3h = 0.0

    if not neighbor_starts.empty:
        n_starts_utc = pd.to_datetime(neighbor_starts["started_at"], utc=True)
        known_neighbors = neighbor_starts[n_starts_utc <= t_utc].copy()
        if not known_neighbors.empty:
            known_neighbors["started_at"] = pd.to_datetime(known_neighbors["started_at"], utc=True)
            known_neighbors = known_neighbors.sort_values("started_at").reset_index(drop=True)
            kn_ns = _series_to_utc_ns(known_neighbors["started_at"])
            neighbor_hours_since_start = float(_hours_since_last_event(kn_ns, t_arr)[0])

            # Strict half-open windows [T - W, T) matching build_feature_matrix
            mask_1h = (kn_ns >= t_ns - _NS_PER_HOUR) & (kn_ns < t_ns)
            mask_3h = (kn_ns >= t_ns - 3 * _NS_PER_HOUR) & (kn_ns < t_ns)
            mask_6h = (kn_ns >= t_ns - 6 * _NS_PER_HOUR) & (kn_ns < t_ns)

            neighbor_starts_1h = float(np.sum(mask_1h))
            neighbor_starts_3h = float(np.sum(mask_3h))
            neighbor_starts_6h = float(np.sum(mask_6h))

            reg_series = known_neighbors["region"]
            is_kyiv_obl = (reg_series == "Київська область").to_numpy()
            kyiv_obl_starts_1h = float(np.sum(mask_1h & is_kyiv_obl))
            kyiv_obl_starts_3h = float(np.sum(mask_3h & is_kyiv_obl))
            if np.any(is_kyiv_obl):
                kyiv_obl_hours_since_start = float(_hours_since_last_event(kn_ns[is_kyiv_obl], t_arr)[0])

            is_east = reg_series.isin(EAST_CORRIDOR_REGIONS).to_numpy()
            if np.any(is_east):
                east_corridor_hours_since_start = float(_hours_since_last_event(kn_ns[is_east], t_arr)[0])
            mask_east_12h = is_east & (kn_ns >= t_ns - 12 * _NS_PER_HOUR) & (kn_ns < t_ns)
            if np.any(mask_east_12h):
                dt_hours = (t_ns - kn_ns[mask_east_12h]) / float(_NS_PER_HOUR)
                east_corridor_decay_12h = float(np.sum(np.power(0.5, dt_hours / 3.0)))

            is_west_south = reg_series.isin(WEST_SOUTH_REGIONS).to_numpy()
            west_south_starts_3h = float(np.sum(mask_3h & is_west_south))

            is_known_region = reg_series.isin(NEIGHBOR_REGIONS).to_numpy()
            if np.any(mask_3h & is_known_region):
                neighbor_distinct_3h = float(reg_series[mask_3h & is_known_region].nunique())

    # Kyiv local time features
    t_kyiv = t_utc.astimezone(KYIV_TZ)
    hour = t_kyiv.hour
    frac_hour = hour + t_kyiv.minute / 60.0 + t_kyiv.second / 3600.0
    dow = t_kyiv.dayofweek
    is_weekend = 1.0 if dow >= 5 else 0.0

    return {
        "kyiv_is_active_at_T": float(is_active),
        "kyiv_active_duration_min_at_T": float(active_duration_min),
        "kyiv_hours_since_last_start": float(hours_since_start),
        "kyiv_hours_since_last_end": float(hours_since_end),
        "kyiv_minutes_last_1h": float(min_1h),
        "kyiv_minutes_last_3h": float(min_3h),
        "kyiv_minutes_last_6h": float(min_6h),
        "kyiv_minutes_last_12h": float(min_12h),
        "kyiv_minutes_last_24h": float(min_24h),
        "neighbor_starts_last_1h": float(neighbor_starts_1h),
        "neighbor_starts_last_3h": float(neighbor_starts_3h),
        "neighbor_starts_last_6h": float(neighbor_starts_6h),
        "kyiv_oblast_starts_last_1h": float(kyiv_obl_starts_1h),
        "kyiv_oblast_starts_last_3h": float(kyiv_obl_starts_3h),
        "neighbor_hours_since_last_start": float(neighbor_hours_since_start),
        "hour_of_day_kyiv": float(hour),
        "hour_sin": float(np.sin(2.0 * np.pi * frac_hour / 24.0)),
        "hour_cos": float(np.cos(2.0 * np.pi * frac_hour / 24.0)),
        "day_of_week_kyiv": float(dow),
        "is_weekend_kyiv": float(is_weekend),
        "kyiv_duration_decay_48h": float(kyiv_duration_decay_48h),
        "east_corridor_decay_12h": float(east_corridor_decay_12h),
        "kyiv_last_alert_dur_decay": float(kyiv_last_alert_dur_decay),
        "kyiv_oblast_hours_since_last_start": float(kyiv_obl_hours_since_start),
        "east_corridor_hours_since_last_start": float(east_corridor_hours_since_start),
        "west_south_starts_last_3h": float(west_south_starts_3h),
        "neighbor_distinct_regions_3h": float(neighbor_distinct_3h),
        "kyiv_onset_rate_14d": float(kyiv_onset_rate_14d),
    }


def build_feature_matrix(
    grid: pd.DatetimeIndex,
    kyiv_alerts: pd.DataFrame,
    neighbor_starts: pd.DataFrame,
) -> pd.DataFrame:
    """Build feature matrix for all timestamps in the grid.

    Vectorized NumPy implementation with exact causal equivalence to
    extract_single_timestamp_features on any timestamp (hourly or sub-hourly).
    """
    if len(grid) == 0:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    grid_utc = pd.DatetimeIndex([_ensure_utc(t) for t in grid])
    grid_ns = grid_utc.as_unit("ns").asi8
    n_points = len(grid_utc)

    # 1. Kyiv historical duration windows & instantaneous status at T
    is_active_arr = np.zeros(n_points, dtype=float)
    active_dur_arr = np.zeros(n_points, dtype=float)
    hours_since_start_arr = np.full(n_points, CAP_HOURS_SINCE_EVENT, dtype=float)
    hours_since_end_arr = np.full(n_points, CAP_HOURS_SINCE_EVENT, dtype=float)
    last_closed_dur_arr = np.zeros(n_points, dtype=float)

    lag_1h = np.zeros(n_points, dtype=float)
    lag_3h = np.zeros(n_points, dtype=float)
    lag_6h = np.zeros(n_points, dtype=float)
    lag_12h = np.zeros(n_points, dtype=float)
    lag_24h = np.zeros(n_points, dtype=float)
    kyiv_dur_decay_48h = np.zeros(n_points, dtype=float)
    kyiv_onset_rate_14d = _compute_onset_rate_14d_for_points(
        grid_ns,
        np.array([], dtype=np.int64),
        np.array([], dtype=np.int64),
        np.array([], dtype=np.float64),
    )

    if not kyiv_alerts.empty:
        alerts_sorted = kyiv_alerts.copy()
        alerts_sorted["started_at"] = pd.to_datetime(alerts_sorted["started_at"], utc=True)
        alerts_sorted["finished_at"] = pd.to_datetime(alerts_sorted["finished_at"], utc=True)
        alerts_sorted = alerts_sorted.sort_values("started_at").reset_index(drop=True)

        a_starts_ns = _series_to_utc_ns(alerts_sorted["started_at"])
        a_ends_ns_filled = _series_to_utc_ns(alerts_sorted["finished_at"], fill_nat=_FAR_FUTURE)

        # Cumulative minutes across 48 hourly lag bins [T - k*1h, T - (k-1)*1h)
        ms, me, prefix_before = _merge_alert_intervals(a_starts_ns, a_ends_ns_filled)
        offsets = np.arange(0, 49, dtype=np.int64) * _NS_PER_HOUR
        q_matrix = grid_ns[:, None] - offsets[None, :]
        cum_mat = _cumulative_alert_minutes(q_matrix.ravel(), ms, me, prefix_before).reshape(n_points, 49)
        bins_48 = cum_mat[:, :-1] - cum_mat[:, 1:]

        lag_1h = bins_48[:, 0]
        lag_3h = bins_48[:, :3].sum(axis=1)
        lag_6h = bins_48[:, :6].sum(axis=1)
        lag_12h = bins_48[:, :12].sum(axis=1)
        lag_24h = bins_48[:, :24].sum(axis=1)
        kyiv_dur_decay_48h = bins_48 @ _exp_decay_weights(48, 12.0)
        kyiv_onset_rate_14d = _compute_onset_rate_14d_for_points(grid_ns, ms, me, prefix_before)

        # Instantaneous state at T (vectorized)
        hours_since_start_arr = _hours_since_last_event(a_starts_ns, grid_ns)
        idx_s = np.searchsorted(a_starts_ns, grid_ns, side="right")
        has_start = idx_s > 0
        if np.any(has_start):
            prefix_max_end = np.maximum.accumulate(a_ends_ns_filled)
            active_mask = np.zeros(n_points, dtype=bool)
            active_mask[has_start] = prefix_max_end[idx_s[has_start] - 1] > grid_ns[has_start]
            if np.any(active_mask):
                is_active_arr[active_mask] = 1.0
                active_indices = np.flatnonzero(active_mask)
                cand_idx = idx_s[active_indices] - 1
                direct_ok = a_ends_ns_filled[cand_idx] > grid_ns[active_indices]

                if np.all(direct_ok):
                    active_start_ns = a_starts_ns[cand_idx]
                else:
                    active_start_ns = np.empty(len(active_indices), dtype=np.int64)
                    active_start_ns[direct_ok] = a_starts_ns[cand_idx[direct_ok]]
                    for pos in np.flatnonzero(~direct_ok):
                        gi = active_indices[pos]
                        t_val = grid_ns[gi]
                        j_lim = idx_s[gi]
                        open_pos = np.flatnonzero(a_ends_ns_filled[:j_lim] > t_val)[-1]
                        active_start_ns[pos] = a_starts_ns[open_pos]

                active_dur_arr[active_indices] = (grid_ns[active_indices] - active_start_ns) / _NS_PER_MIN

        # Closed alerts with non-null finished_at
        closed_mask = ~alerts_sorted["finished_at"].isna()
        if closed_mask.any():
            closed_df = (
                alerts_sorted.loc[closed_mask]
                .sort_values(["finished_at", "started_at"])
                .reset_index(drop=True)
            )
            closed_ends_ns = _series_to_utc_ns(closed_df["finished_at"])
            closed_starts_ns = _series_to_utc_ns(closed_df["started_at"])
            closed_durs_min = (closed_ends_ns - closed_starts_ns) / _NS_PER_MIN

            hours_since_end_arr = _hours_since_last_event(closed_ends_ns, grid_ns)
            idx_e = np.searchsorted(closed_ends_ns, grid_ns, side="right")
            has_end = idx_e > 0
            if np.any(has_end):
                last_closed_dur_arr[has_end] = closed_durs_min[idx_e[has_end] - 1]

    inactive_echo_mask = (is_active_arr == 0.0) & (last_closed_dur_arr > 0.0)
    last_alert_dur_decay_arr = np.zeros(n_points, dtype=float)
    if np.any(inactive_echo_mask):
        capped_durs = np.minimum(MAX_DECAY_ALERT_DUR_MIN, last_closed_dur_arr[inactive_echo_mask])
        last_alert_dur_decay_arr[inactive_echo_mask] = capped_durs * np.power(
            0.5, hours_since_end_arr[inactive_echo_mask] / 6.0
        )

    # 2. Neighbor starts: continuous-time binary-search windows [T - W, T) & continuous decay
    neigh_1h = np.zeros(n_points, dtype=float)
    neigh_3h = np.zeros(n_points, dtype=float)
    neigh_6h = np.zeros(n_points, dtype=float)
    obl_1h = np.zeros(n_points, dtype=float)
    obl_3h = np.zeros(n_points, dtype=float)
    hours_since_neigh_arr = np.full(n_points, CAP_HOURS_SINCE_EVENT, dtype=float)
    east_decay_12h = np.zeros(n_points, dtype=float)
    obl_hours_since_arr = np.full(n_points, CAP_HOURS_SINCE_EVENT, dtype=float)
    east_hours_since_arr = np.full(n_points, CAP_HOURS_SINCE_EVENT, dtype=float)
    west_south_3h = np.zeros(n_points, dtype=float)
    distinct_regions_3h = np.zeros(n_points, dtype=float)

    if not neighbor_starts.empty:
        n_df = neighbor_starts.copy()
        n_df["started_at"] = pd.to_datetime(n_df["started_at"], utc=True)
        n_df = n_df.dropna(subset=["started_at"]).sort_values("started_at").reset_index(drop=True)

        if not n_df.empty:
            n_starts_ns = _series_to_utc_ns(n_df["started_at"])
            hours_since_neigh_arr = _hours_since_last_event(n_starts_ns, grid_ns)

            hi_all = np.searchsorted(n_starts_ns, grid_ns, side="left")
            neigh_1h = (hi_all - np.searchsorted(n_starts_ns, grid_ns - _NS_PER_HOUR, side="left")).astype(float)
            neigh_3h = (hi_all - np.searchsorted(n_starts_ns, grid_ns - 3 * _NS_PER_HOUR, side="left")).astype(float)
            neigh_6h = (hi_all - np.searchsorted(n_starts_ns, grid_ns - 6 * _NS_PER_HOUR, side="left")).astype(float)

            obl_ns = n_starts_ns[(n_df["region"] == "Київська область").to_numpy()]
            if len(obl_ns) > 0:
                obl_hours_since_arr = _hours_since_last_event(obl_ns, grid_ns)
                hi_obl = np.searchsorted(obl_ns, grid_ns, side="left")
                obl_1h = (hi_obl - np.searchsorted(obl_ns, grid_ns - _NS_PER_HOUR, side="left")).astype(float)
                obl_3h = (hi_obl - np.searchsorted(obl_ns, grid_ns - 3 * _NS_PER_HOUR, side="left")).astype(float)

            east_ns = n_starts_ns[n_df["region"].isin(EAST_CORRIDOR_REGIONS).to_numpy()]
            if len(east_ns) > 0:
                east_hours_since_arr = _hours_since_last_event(east_ns, grid_ns)
                lo_east = np.searchsorted(east_ns, grid_ns - 12 * _NS_PER_HOUR, side="left")
                hi_east = np.searchsorted(east_ns, grid_ns, side="left")
                counts = hi_east - lo_east
                active_east = np.flatnonzero(counts > 0)
                if len(active_east) > 0:
                    act_lo = lo_east[active_east]
                    act_cnt = counts[active_east]
                    seg_starts = np.zeros(len(active_east), dtype=np.int64)
                    if len(active_east) > 1:
                        seg_starts[1:] = np.cumsum(act_cnt[:-1])
                    total_pairs = int(act_cnt.sum())
                    event_idx = np.repeat(act_lo - seg_starts, act_cnt) + np.arange(
                        total_pairs, dtype=np.int64
                    )
                    grid_rep = np.repeat(grid_ns[active_east], act_cnt)
                    dt_hours = (grid_rep - east_ns[event_idx]) / float(_NS_PER_HOUR)
                    weights = np.power(0.5, dt_hours / 3.0)
                    east_decay_12h[active_east] = np.add.reduceat(weights, seg_starts)

            ws_ns = n_starts_ns[n_df["region"].isin(WEST_SOUTH_REGIONS).to_numpy()]
            if len(ws_ns) > 0:
                hi_ws = np.searchsorted(ws_ns, grid_ns, side="left")
                west_south_3h = (
                    hi_ws - np.searchsorted(ws_ns, grid_ns - 3 * _NS_PER_HOUR, side="left")
                ).astype(float)

            for reg_name in NEIGHBOR_REGIONS:
                rs = n_starts_ns[(n_df["region"] == reg_name).to_numpy()]
                if len(rs) > 0:
                    c = np.searchsorted(rs, grid_ns, side="left") - np.searchsorted(
                        rs, grid_ns - 3 * _NS_PER_HOUR, side="left"
                    )
                    distinct_regions_3h += (c > 0).astype(float)

    # 3. Kyiv local calendar features
    grid_kyiv = grid_utc.tz_convert(KYIV_TZ)
    hours_kyiv = grid_kyiv.hour.to_numpy(dtype=float)
    frac_hours = (
        hours_kyiv
        + grid_kyiv.minute.to_numpy(dtype=float) / 60.0
        + grid_kyiv.second.to_numpy(dtype=float) / 3600.0
    )
    dows_kyiv = grid_kyiv.dayofweek.to_numpy(dtype=float)
    is_weekend_kyiv = (dows_kyiv >= 5).astype(float)
    hour_sin = np.sin(2.0 * np.pi * frac_hours / 24.0)
    hour_cos = np.cos(2.0 * np.pi * frac_hours / 24.0)

    return pd.DataFrame(
        {
            "kyiv_is_active_at_T": is_active_arr,
            "kyiv_active_duration_min_at_T": active_dur_arr,
            "kyiv_hours_since_last_start": hours_since_start_arr,
            "kyiv_hours_since_last_end": hours_since_end_arr,
            "kyiv_minutes_last_1h": lag_1h,
            "kyiv_minutes_last_3h": lag_3h,
            "kyiv_minutes_last_6h": lag_6h,
            "kyiv_minutes_last_12h": lag_12h,
            "kyiv_minutes_last_24h": lag_24h,
            "neighbor_starts_last_1h": neigh_1h,
            "neighbor_starts_last_3h": neigh_3h,
            "neighbor_starts_last_6h": neigh_6h,
            "kyiv_oblast_starts_last_1h": obl_1h,
            "kyiv_oblast_starts_last_3h": obl_3h,
            "neighbor_hours_since_last_start": hours_since_neigh_arr,
            "hour_of_day_kyiv": hours_kyiv,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "day_of_week_kyiv": dows_kyiv,
            "is_weekend_kyiv": is_weekend_kyiv,
            "kyiv_duration_decay_48h": kyiv_dur_decay_48h,
            "east_corridor_decay_12h": east_decay_12h,
            "kyiv_last_alert_dur_decay": last_alert_dur_decay_arr,
            "kyiv_oblast_hours_since_last_start": obl_hours_since_arr,
            "east_corridor_hours_since_last_start": east_hours_since_arr,
            "west_south_starts_last_3h": west_south_3h,
            "neighbor_distinct_regions_3h": distinct_regions_3h,
            "kyiv_onset_rate_14d": kyiv_onset_rate_14d,
        },
        index=grid,
    )
