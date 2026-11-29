"""Tests for timezone handling, Kyiv local time conversions, and DST transitions."""

from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import pytest
import zoneinfo

from src.data.grid import make_hourly_grid
from src.features.builder import build_feature_matrix
from src.service import ForecastError, parse_user_timestamp, resolve_timezone

KYIV_TZ = zoneinfo.ZoneInfo("Europe/Kyiv")


def test_utc_grid_is_continuous_and_strictly_monotonic():
    """UTC grid over 1 full year must have exactly 1-hour difference with zero jumps."""
    grid = make_hourly_grid(
        pd.Timestamp("2025-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2026-01-01 00:00:00", tz="UTC"),
    )
    diffs = grid.to_series().diff().dropna()
    assert (diffs == pd.Timedelta(hours=1)).all()
    assert len(grid) == 8760  # non-leap year hours


def test_kyiv_hour_summer_vs_winter():
    """Verify offset: UTC+3 in summer (EEST), UTC+2 in winter (EET)."""
    t_winter = pd.Timestamp("2026-01-15 12:00:00", tz="UTC")
    grid_winter = pd.DatetimeIndex([t_winter])
    empty_alerts = pd.DataFrame(columns=["started_at", "finished_at"])
    empty_neigh = pd.DataFrame(columns=["region", "started_at"])

    feats_w = build_feature_matrix(grid_winter, empty_alerts, empty_neigh)
    assert feats_w.loc[t_winter, "hour_of_day_kyiv"] == 14.0

    t_summer = pd.Timestamp("2026-07-15 12:00:00", tz="UTC")
    grid_summer = pd.DatetimeIndex([t_summer])
    feats_s = build_feature_matrix(grid_summer, empty_alerts, empty_neigh)
    assert feats_s.loc[t_summer, "hour_of_day_kyiv"] == 15.0


def test_dst_spring_transition_2026():
    """In March 2026 (last Sunday, March 29), Kyiv switches from UTC+2 to UTC+3."""
    grid = make_hourly_grid(
        pd.Timestamp("2026-03-28 22:00:00", tz="UTC"),
        pd.Timestamp("2026-03-29 04:00:00", tz="UTC"),
    )
    empty_alerts = pd.DataFrame(columns=["started_at", "finished_at"])
    empty_neigh = pd.DataFrame(columns=["region", "started_at"])

    feats = build_feature_matrix(grid, empty_alerts, empty_neigh)

    assert len(feats) == 6
    assert feats.loc[pd.Timestamp("2026-03-29 00:00:00", tz="UTC"), "hour_of_day_kyiv"] == 2.0
    assert feats.loc[pd.Timestamp("2026-03-29 01:00:00", tz="UTC"), "hour_of_day_kyiv"] == 4.0
    assert feats.loc[pd.Timestamp("2026-03-29 02:00:00", tz="UTC"), "hour_of_day_kyiv"] == 5.0


def test_dst_autumn_transition_2026():
    """In October 2026 (last Sunday, October 25), Kyiv switches from UTC+3 to UTC+2."""
    grid = make_hourly_grid(
        pd.Timestamp("2026-10-24 22:00:00", tz="UTC"),
        pd.Timestamp("2026-10-25 04:00:00", tz="UTC"),
    )
    empty_alerts = pd.DataFrame(columns=["started_at", "finished_at"])
    empty_neigh = pd.DataFrame(columns=["region", "started_at"])

    feats = build_feature_matrix(grid, empty_alerts, empty_neigh)
    assert feats.loc[pd.Timestamp("2026-10-24 23:00:00", tz="UTC"), "hour_of_day_kyiv"] == 2.0
    assert feats.loc[pd.Timestamp("2026-10-25 00:00:00", tz="UTC"), "hour_of_day_kyiv"] == 3.0
    assert feats.loc[pd.Timestamp("2026-10-25 01:00:00", tz="UTC"), "hour_of_day_kyiv"] == 3.0
    assert feats.loc[pd.Timestamp("2026-10-25 02:00:00", tz="UTC"), "hour_of_day_kyiv"] == 4.0


def test_cyclical_hour_encodings():
    """Verify trigonometric properties of hour_sin and hour_cos."""
    grid = make_hourly_grid(
        pd.Timestamp("2026-08-01 00:00:00", tz="UTC"),
        pd.Timestamp("2026-08-02 00:00:00", tz="UTC"),
    )
    empty_alerts = pd.DataFrame(columns=["started_at", "finished_at"])
    empty_neigh = pd.DataFrame(columns=["region", "started_at"])

    feats = build_feature_matrix(grid, empty_alerts, empty_neigh)
    sin_sq = feats["hour_sin"] ** 2
    cos_sq = feats["hour_cos"] ** 2
    np.testing.assert_allclose(sin_sq + cos_sq, 1.0, atol=1e-5)


def test_day_of_week_and_weekend():
    """Verify correct Monday=0 .. Sunday=6 mapping and weekend indicators."""
    days = [
        pd.Timestamp("2026-08-07 12:00:00", tz="UTC"),
        pd.Timestamp("2026-08-08 12:00:00", tz="UTC"),
        pd.Timestamp("2026-08-09 12:00:00", tz="UTC"),
        pd.Timestamp("2026-08-10 12:00:00", tz="UTC"),
    ]
    grid = pd.DatetimeIndex(days)
    empty_alerts = pd.DataFrame(columns=["started_at", "finished_at"])
    empty_neigh = pd.DataFrame(columns=["region", "started_at"])

    feats = build_feature_matrix(grid, empty_alerts, empty_neigh)

    assert feats.loc[days[0], "day_of_week_kyiv"] == 4.0
    assert feats.loc[days[0], "is_weekend_kyiv"] == 0.0
    assert feats.loc[days[1], "day_of_week_kyiv"] == 5.0
    assert feats.loc[days[1], "is_weekend_kyiv"] == 1.0
    assert feats.loc[days[2], "day_of_week_kyiv"] == 6.0
    assert feats.loc[days[2], "is_weekend_kyiv"] == 1.0
    assert feats.loc[days[3], "day_of_week_kyiv"] == 0.0
    assert feats.loc[days[3], "is_weekend_kyiv"] == 0.0


def test_parse_user_timestamp_dst_and_relative_formats():
    """parse_user_timestamp must handle DST fall-back/spring-forward, HH:MM, and -2h offsets."""
    # Autumn DST ambiguous 03:30 Kyiv -> must not raise ValueError
    autumn = parse_user_timestamp("2026-10-25 03:30:00")
    assert autumn == pd.Timestamp("2026-10-25 00:30:00", tz="UTC")

    # Spring DST nonexistent 03:30 Kyiv -> shifts forward to 04:00 EEST (01:00 UTC)
    spring = parse_user_timestamp("2026-03-29 03:30:00")
    assert spring == pd.Timestamp("2026-03-29 01:00:00", tz="UTC")

    ref_now = datetime(2026, 10, 12, 16, 0, 0, tzinfo=timezone.utc)
    # Time-only today in Kyiv (Oct 12 is EEST = UTC+3)
    assert parse_user_timestamp("18:30", now_utc=ref_now) == pd.Timestamp("2026-10-12 15:30:00", tz="UTC")
    # Relative offset
    assert parse_user_timestamp("-2h", now_utc=ref_now) == pd.Timestamp("2026-10-12 14:00:00", tz="UTC")
    assert parse_user_timestamp("30m ago", now_utc=ref_now) == pd.Timestamp("2026-10-12 15:30:00", tz="UTC")


def test_resolve_timezone_and_parse_with_custom_tz(monkeypatch):
    """Custom --tz / KYIV_FORECAST_TZ must resolve zones, aliases, offsets, and midnight dates."""
    tz_def, lbl_def = resolve_timezone(None)
    assert lbl_def == "Europe/Kyiv"
    assert tz_def == KYIV_TZ

    for spec, expected_lbl in [
        ("Europe/Warsaw", "Europe/Warsaw"),
        ("europe/warsaw", "Europe/Warsaw"),
        ("warsaw", "Europe/Warsaw"),
        ("UTC", "UTC"),
    ]:
        _, lbl = resolve_timezone(spec)
        assert lbl == expected_lbl

    _, sys_lbl = resolve_timezone("system")
    assert bool(sys_lbl)

    tz_plus1, lbl_plus1 = resolve_timezone("+01:00")
    assert lbl_plus1 == "UTC+01:00"
    assert tz_plus1.utcoffset(None) == timedelta(hours=1)

    tz_minus5, lbl_minus5 = resolve_timezone("-5")
    assert lbl_minus5 == "UTC-05:00"
    assert tz_minus5.utcoffset(None) == timedelta(hours=-5)

    tz_plus2, lbl_plus2 = resolve_timezone("UTC+02:00")
    assert lbl_plus2 == "UTC+02:00"
    assert tz_plus2.utcoffset(None) == timedelta(hours=2)

    monkeypatch.setenv("KYIV_FORECAST_TZ", "Europe/Warsaw")
    _, env_lbl = resolve_timezone(None)
    assert env_lbl == "Europe/Warsaw"
    monkeypatch.delenv("KYIV_FORECAST_TZ")

    # Midnight boundary: 22:20Z is 00:20 Nov 30 in Kyiv, but 23:20 Nov 29 in Warsaw
    ref_midnight = datetime(2026, 11, 29, 22, 20, 0, tzinfo=timezone.utc)
    assert parse_user_timestamp("23:15", now_utc=ref_midnight, tz="Europe/Warsaw") == pd.Timestamp(
        "2026-11-29 22:15:00", tz="UTC"
    )

    with pytest.raises(ForecastError):
        resolve_timezone("Invalid/Nowhere")
