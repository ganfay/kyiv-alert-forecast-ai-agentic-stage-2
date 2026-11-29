"""Tests for data fetching, parsing, snapshot ordering, and grid splitting pipeline."""

from pathlib import Path
import pandas as pd
import pytest

from src.data.fetcher import get_latest_snapshot, parse_snapshot_timestamp
from src.data.grid import (
    TEST_END,
    TEST_START,
    TRAIN_START,
    VAL_START,
    compute_continuation_target,
    compute_target,
    make_hourly_grid,
    split_time_series,
)
from src.data.parser import (
    NEIGHBOR_REGIONS,
    parse_kyiv_digital_html,
    parse_volunteer_neighbor_alerts,
    parse_volunteer_neighbor_starts,
)


def test_parse_kyiv_digital_html_core_subminute_and_long_single_line():
    """Verify start/end pairing, ongoing NaT, sub-minute duration, duplicate starts, and single-line HTML."""
    html_rows = [
        # Newest first: active ongoing alert at 18:00 12.10.26
        "<tr><td>18:00 12.10.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>",
        # Sub-minute alert sharing exact HH:MM (47 seconds with nbsp)
        "<tr><td>15:10 12.10.26</td><td>🟢 Відбій тривоги</td><td>47\xa0секунд</td></tr>",
        "<tr><td>15:10 12.10.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>",
        # Duplicate consecutive start at same minute before normal end
        "<tr><td>12:30 12.10.26</td><td>🟢 Відбій тривоги</td><td>1\xa0годину 30\xa0хвилин</td></tr>",
        "<tr><td>11:00 12.10.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>",
        "<tr><td>11:00 12.10.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>",
        # Unclosed start followed 6 hours later -> capped at +4h
        "<tr><td>01:00 12.10.26</td><td>🔴 Повітряна тривога! " + ("x" * 320) + "</td><td></td></tr>",
    ]
    single_line_html = "<table>" + "".join(html_rows) + "</table>"

    alerts = parse_kyiv_digital_html(single_line_html)
    assert list(alerts.columns) == ["started_at", "finished_at", "duration_minutes"]
    assert len(alerts) == 4
    assert alerts["started_at"].is_monotonic_increasing

    # Row 0: unclosed 01:00 -> capped at 05:00 (240 min)
    assert alerts.loc[0, "duration_minutes"] == pytest.approx(240.0)
    # Row 1: 11:00 -> 12:30 (90 min)
    assert alerts.loc[1, "duration_minutes"] == pytest.approx(90.0)
    # Row 2: sub-minute alert (47s -> > 0 and finished_at > started_at)
    assert alerts.loc[2, "finished_at"] > alerts.loc[2, "started_at"]
    assert alerts.loc[2, "duration_minutes"] == pytest.approx(47.0 / 60.0)
    # Row 3: ongoing
    assert pd.isna(alerts.loc[3, "finished_at"])
    assert pd.isna(alerts.loc[3, "duration_minutes"])


def test_parse_kyiv_digital_dst_autumn_fold():
    """Autumn DST rollback (03:00-03:59 twice) must resolve fold=1 and never yield negative duration."""
    html = """
    <table>
      <tr><td>03:40 25.10.26</td><td>🟢 Відбій тривоги</td><td>1\xa0годину 30\xa0хвилин</td></tr>
      <tr><td>03:10 25.10.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>
      <tr><td>03:20 25.10.26</td><td>🟢 Відбій тривоги</td><td>50\xa0хвилин</td></tr>
      <tr><td>03:30 25.10.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>
    </table>
    """
    # Note: 03:30 EEST -> 03:20 EET is older? Actually wait: in chronological order,
    # if 03:30 EEST (00:30 UTC) -> 03:20 EET (01:20 UTC), that's 50 min.
    # Let's test both cases in separate HTML tables cleanly.
    html_cross_fold = """
    <table>
      <tr><td>03:20 25.10.26</td><td>🟢 Відбій тривоги</td><td>50\xa0хвилин</td></tr>
      <tr><td>03:30 25.10.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>
    </table>
    """
    df1 = parse_kyiv_digital_html(html_cross_fold)
    assert len(df1) == 1
    assert df1.loc[0, "started_at"] == pd.Timestamp("2026-10-25 00:30:00", tz="UTC")
    assert df1.loc[0, "finished_at"] == pd.Timestamp("2026-10-25 01:20:00", tz="UTC")
    assert df1.loc[0, "duration_minutes"] == pytest.approx(50.0)

    html_90m_fold = """
    <table>
      <tr><td>03:40 25.10.26</td><td>🟢 Відбій тривоги</td><td>1\xa0годину 30\xa0хвилин</td></tr>
      <tr><td>03:10 25.10.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>
    </table>
    """
    df2 = parse_kyiv_digital_html(html_90m_fold)
    assert len(df2) == 1
    assert df2.loc[0, "started_at"] == pd.Timestamp("2026-10-25 00:10:00", tz="UTC")
    assert df2.loc[0, "finished_at"] == pd.Timestamp("2026-10-25 01:40:00", tz="UTC")
    assert df2.loc[0, "duration_minutes"] == pytest.approx(90.0)


def test_snapshot_timestamp_and_chronological_latest(tmp_path: Path):
    """get_latest_snapshot must order chronologically across T and _ filename styles."""
    early = tmp_path / "stats_20261012_010000Z.html"
    late = tmp_path / "stats_20261012T230000Z.html"
    content = "<table><tr><td>12:00 12.10.26</td><td>🔴 Повітряна тривога!</td><td></td></tr></table>"
    early.write_text(content, encoding="utf-8")
    late.write_text(content, encoding="utf-8")

    latest = get_latest_snapshot(tmp_path)
    assert latest == late
    assert parse_snapshot_timestamp(late) == pd.Timestamp("2026-10-12 23:00:00", tz="UTC").to_pydatetime()

    parsed = parse_kyiv_digital_html(latest)
    assert parsed.attrs["snapshot_time_utc"] == pd.Timestamp("2026-10-12 23:00:00", tz="UTC")


def test_volunteer_neighbor_parsing_inline_csv(tmp_path: Path):
    """Verify neighbor CSV filtering, UTC normalization, and discarding fabricated columns."""
    csv_path = tmp_path / "volunteer.csv"
    csv_path.write_text(
        "region,started_at,finished_at,naive\n"
        "Одеська область,2026-08-01 10:00:00+00:00,2026-08-01 10:30:00+00:00,True\n"
        "Сумська область,2026-08-01 12:00:00+00:00,2026-08-01 12:30:00+00:00,True\n"
        "Київська область,2026-08-01 11:00:00+00:00,2026-08-01 12:15:00+00:00,False\n",
        encoding="utf-8",
    )

    neigh = parse_volunteer_neighbor_starts(csv_path)
    assert list(neigh.columns) == ["region", "started_at"]
    assert len(neigh) == 2
    assert set(neigh["region"].unique()).issubset(set(NEIGHBOR_REGIONS))
    assert neigh["started_at"].dt.tz is not None
    assert neigh["started_at"].is_monotonic_increasing


def test_compute_target_snapshot_guard_and_subminute():
    """compute_target must reject grids past snapshot_time_utc and include sub-minute alerts."""
    alerts = pd.DataFrame(
        [
            {
                "started_at": pd.Timestamp("2026-08-01 12:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 12:00:47", tz="UTC"),
                "duration_minutes": 47.0 / 60.0,
            }
        ]
    )
    snap_ts = pd.Timestamp("2026-08-01 13:00:00", tz="UTC")
    valid_grid = make_hourly_grid(
        pd.Timestamp("2026-08-01 11:00:00", tz="UTC"),
        pd.Timestamp("2026-08-01 14:00:00", tz="UTC"),
    )
    y = compute_target(valid_grid, alerts, snapshot_time_utc=snap_ts)
    assert y.loc[pd.Timestamp("2026-08-01 12:00:00", tz="UTC")] == 1

    future_grid = make_hourly_grid(
        pd.Timestamp("2026-08-01 12:00:00", tz="UTC"),
        pd.Timestamp("2026-08-01 15:00:00", tz="UTC"),
    )
    with pytest.raises(ValueError, match="snapshot"):
        compute_target(future_grid, alerts, snapshot_time_utc=snap_ts)


def test_grid_partition_integrity():
    """Verify that hourly grid and time-series split have zero gaps and zero overlaps."""
    grid = make_hourly_grid(TRAIN_START, TEST_END)
    assert len(grid) == 40478

    df = pd.DataFrame({"dummy": 1}, index=grid)
    train, val, test = split_time_series(df)

    assert len(train) == 39134
    assert len(val) == 672
    assert len(test) == 672
    assert len(train) + len(val) + len(test) == len(df)

    assert train.index.min() == TRAIN_START
    assert train.index.max() == VAL_START - pd.Timedelta(hours=1)

    assert val.index.min() == VAL_START
    assert val.index.max() == TEST_START - pd.Timedelta(hours=1)

    assert test.index.min() == TEST_START
    assert test.index.max() == TEST_END - pd.Timedelta(hours=1)


def test_parse_volunteer_neighbor_alerts_masks_naive_ends(tmp_path: Path):
    """naive=True synthetic finished_at must be masked to NaT while naive=False is preserved."""
    csv_path = tmp_path / "volunteer_alerts.csv"
    csv_path.write_text(
        "region,started_at,finished_at,naive\n"
        "Сумська область,2026-08-01 12:00:00+00:00,2026-08-01 12:30:00+00:00,True\n"
        "Київська область,2026-08-01 11:00:00+00:00,2026-08-01 13:15:00+00:00,False\n",
        encoding="utf-8",
    )
    alerts = parse_volunteer_neighbor_alerts(csv_path)
    assert list(alerts.columns) == ["region", "started_at", "finished_at", "naive"]
    assert len(alerts) == 2
    # Row 0: Київська (naive=False) keeps finished_at
    assert alerts.loc[0, "naive"] == False
    assert alerts.loc[0, "finished_at"] == pd.Timestamp("2026-08-01 13:15:00", tz="UTC")
    # Row 1: Сумська (naive=True) has finished_at masked to NaT
    assert alerts.loc[1, "naive"] == True
    assert pd.isna(alerts.loc[1, "finished_at"])


def test_compute_continuation_target_accuracy_and_snapshot_guard():
    """Y^cont_T must equal 1 iff an alert is active right at T + 1h."""
    alerts = pd.DataFrame(
        [
            {
                "started_at": pd.Timestamp("2026-08-01 10:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 12:30:00", tz="UTC"),
            },
            {
                "started_at": pd.Timestamp("2026-08-01 14:00:00", tz="UTC"),
                "finished_at": pd.NaT,
            },
        ]
    )
    snap_ts = pd.Timestamp("2026-08-01 15:00:00", tz="UTC")
    grid = make_hourly_grid(
        pd.Timestamp("2026-08-01 10:00:00", tz="UTC"),
        pd.Timestamp("2026-08-01 15:00:00", tz="UTC"),
    )
    y_cont = compute_continuation_target(grid, alerts, snapshot_time_utc=snap_ts)
    # T=10:00 -> T+1h=11:00 (active in 10:00-12:30) -> 1
    assert y_cont.loc[pd.Timestamp("2026-08-01 10:00:00", tz="UTC")] == 1
    # T=11:00 -> T+1h=12:00 (active in 10:00-12:30) -> 1
    assert y_cont.loc[pd.Timestamp("2026-08-01 11:00:00", tz="UTC")] == 1
    # T=12:00 -> T+1h=13:00 (ended at 12:30) -> 0
    assert y_cont.loc[pd.Timestamp("2026-08-01 12:00:00", tz="UTC")] == 0
    # T=13:00 -> T+1h=14:00 (second alert starts right at 14:00) -> 1
    assert y_cont.loc[pd.Timestamp("2026-08-01 13:00:00", tz="UTC")] == 1
    # T=14:00 -> T+1h=15:00 (NaT ongoing) -> 1
    assert y_cont.loc[pd.Timestamp("2026-08-01 14:00:00", tz="UTC")] == 1

    bad_grid = make_hourly_grid(
        pd.Timestamp("2026-08-01 14:00:00", tz="UTC"),
        pd.Timestamp("2026-08-01 17:00:00", tz="UTC"),
    )
    with pytest.raises(ValueError, match="snapshot"):
        compute_continuation_target(bad_grid, alerts, snapshot_time_utc=snap_ts)
