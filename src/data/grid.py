"""Time-series hourly grid builder and causal target generators."""

from typing import Optional, Tuple
import numpy as np
import pandas as pd

# Default benchmark split boundaries (half-open intervals [start, end)):
TRAIN_START = pd.Timestamp("2022-03-01 00:00:00", tz="UTC")
VAL_START = pd.Timestamp("2026-08-17 14:00:00", tz="UTC")
TEST_START = pd.Timestamp("2026-09-14 14:00:00", tz="UTC")
TEST_END = pd.Timestamp("2026-10-12 14:00:00", tz="UTC")

_FAR_FUTURE = pd.Timestamp("2100-01-01", tz="UTC")


def _ensure_utc_index(grid: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if grid.tz is None:
        return grid.tz_localize("UTC")
    return grid.tz_convert("UTC")


def _ensure_utc_ts(ts: pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    if ts.tz is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def make_hourly_grid(start_time: pd.Timestamp, end_time: pd.Timestamp) -> pd.DatetimeIndex:
    """Generate hourly timestamp grid [start_time, end_time) in UTC.

    Half-open interval: start_time is included, end_time is excluded.
    """
    start_time = _ensure_utc_ts(start_time)
    end_time = _ensure_utc_ts(end_time)
    return pd.date_range(start_time, end_time, freq="1h", inclusive="left")


def _guard_snapshot_and_prepare_arrays(
    grid: pd.DatetimeIndex,
    alerts_df: pd.DataFrame,
    snapshot_time_utc: Optional[pd.Timestamp],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Validate snapshot observation horizon and return UTC nanosecond arrays."""
    grid_utc = _ensure_utc_index(grid)
    effective_snap = (
        snapshot_time_utc
        if snapshot_time_utc is not None
        else alerts_df.attrs.get("snapshot_time_utc")
    )
    if effective_snap is not None:
        snap_utc = _ensure_utc_ts(effective_snap)
        if grid_utc.max() + pd.Timedelta(hours=1) > snap_utc:
            raise ValueError(
                f"Cannot compute target past snapshot observation time: the last hour "
                f"[{grid_utc.max()}, +1h) is not fully observed at snapshot_time_utc={snap_utc}."
            )

    if alerts_df.empty:
        return None

    alerts_sorted = alerts_df.sort_values("started_at").reset_index(drop=True)
    starts_ns = pd.DatetimeIndex(alerts_sorted["started_at"]).tz_convert("UTC").as_unit("ns").asi8
    finishes_series = pd.to_datetime(alerts_sorted["finished_at"], utc=True).fillna(_FAR_FUTURE)
    finishes_ns = pd.DatetimeIndex(finishes_series).as_unit("ns").asi8
    prefix_max_fin = np.maximum.accumulate(finishes_ns)

    grid_ns = grid_utc.as_unit("ns").asi8
    grid_next_ns = (grid_utc + pd.Timedelta(hours=1)).as_unit("ns").asi8
    return grid_ns, grid_next_ns, starts_ns, finishes_ns, prefix_max_fin


def compute_target(
    grid: pd.DatetimeIndex,
    alerts_df: pd.DataFrame,
    snapshot_time_utc: Optional[pd.Timestamp] = None,
) -> pd.Series:
    """Compute binary target Y_T for each hour T in the grid.

    Y_T = 1 if any alert in alerts_df intersects [T, T + 1h), else 0.
    An alert intersects [T, T + 1h) if:
        started_at < T + 1h AND (finished_at > T OR finished_at is NaT)
    """
    if len(grid) == 0:
        return pd.Series([], index=grid, name="target_in_1h", dtype=int)

    prepped = _guard_snapshot_and_prepare_arrays(grid, alerts_df, snapshot_time_utc)
    if prepped is None:
        return pd.Series(0, index=grid, name="target_in_1h", dtype=int)

    grid_ns, grid_next_ns, starts_ns, _, prefix_max_fin = prepped
    idx_end = np.searchsorted(starts_ns, grid_next_ns, side="left")
    targets = np.zeros(len(grid), dtype=int)
    valid = idx_end > 0
    if np.any(valid):
        targets[valid] = (prefix_max_fin[idx_end[valid] - 1] > grid_ns[valid]).astype(int)

    return pd.Series(targets, index=grid, name="target_in_1h", dtype=int)


def compute_continuation_target(
    grid: pd.DatetimeIndex,
    alerts_df: pd.DataFrame,
    snapshot_time_utc: Optional[pd.Timestamp] = None,
) -> pd.Series:
    """Compute binary continuation target Y^cont_T = 1 iff an alert is active at T + 1h.

    Active at T + 1h means:
        started_at <= T + 1h AND (finished_at > T + 1h OR finished_at is NaT)
    """
    if len(grid) == 0:
        return pd.Series([], index=grid, name="target_active_at_1h", dtype=int)

    prepped = _guard_snapshot_and_prepare_arrays(grid, alerts_df, snapshot_time_utc)
    if prepped is None:
        return pd.Series(0, index=grid, name="target_active_at_1h", dtype=int)

    _, grid_next_ns, starts_ns, _, prefix_max_fin = prepped
    idx = np.searchsorted(starts_ns, grid_next_ns, side="right")
    targets = np.zeros(len(grid), dtype=int)
    valid = idx > 0
    if np.any(valid):
        targets[valid] = (prefix_max_fin[idx[valid] - 1] > grid_next_ns[valid]).astype(int)

    return pd.Series(targets, index=grid, name="target_active_at_1h", dtype=int)


def compute_dynamic_splits(
    snapshot_ts: pd.Timestamp,
    neighbor_max_ts: Optional[pd.Timestamp] = None,
    train_start: pd.Timestamp = TRAIN_START,
    val_days: int = 28,
    test_days: int = 28,
) -> Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Compute chronological Train/Val/Test bounds capped by joint data coverage."""
    snap_utc = _ensure_utc_ts(snapshot_ts)
    effective_end = snap_utc.floor("h")
    if neighbor_max_ts is not None and not pd.isna(neighbor_max_ts):
        neigh_utc = _ensure_utc_ts(neighbor_max_ts)
        effective_end = min(effective_end, (neigh_utc + pd.Timedelta(hours=1)).floor("h"))

    test_start = effective_end - pd.Timedelta(days=test_days)
    val_start = test_start - pd.Timedelta(days=val_days)
    train_start_utc = _ensure_utc_ts(train_start)
    if val_start <= train_start_utc:
        raise ValueError(
            f"Insufficient history for dynamic splits: val_start={val_start} <= train_start={train_start_utc}."
        )
    return train_start_utc, val_start, test_start, effective_end


def split_time_series(
    df: pd.DataFrame,
    train_start: pd.Timestamp = TRAIN_START,
    val_start: pd.Timestamp = VAL_START,
    test_start: pd.Timestamp = TEST_START,
    test_end: pd.Timestamp = TEST_END,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split time-series DataFrame into strictly chronological Train, Val, and Test splits.

    Ensures zero gap and zero overlap:
        Train: [train_start, val_start)
        Val:   [val_start, test_start)
        Test:  [test_start, test_end)
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame must be indexed by pd.DatetimeIndex.")

    train_df = df[(df.index >= train_start) & (df.index < val_start)]
    val_df = df[(df.index >= val_start) & (df.index < test_start)]
    test_df = df[(df.index >= test_start) & (df.index < test_end)]

    return train_df, val_df, test_df
