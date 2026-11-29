"""Tests for temporal leakage prevention, strict causality, and single/matrix parity."""

import numpy as np
import pandas as pd
import pytest

from src.data.grid import compute_target, make_hourly_grid
from src.features.builder import (
    CAP_HOURS_SINCE_EVENT,
    FEATURE_COLUMNS,
    MAX_DECAY_ALERT_DUR_MIN,
    build_feature_matrix,
    extract_single_timestamp_features,
)


@pytest.fixture
def sample_data():
    """Create controlled sample alert history and neighbor starts."""
    kyiv_alerts = pd.DataFrame(
        [
            {
                "started_at": pd.Timestamp("2026-08-01 10:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 11:30:00", tz="UTC"),
                "duration_minutes": 90.0,
            },
            {
                "started_at": pd.Timestamp("2026-08-01 15:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 18:00:00", tz="UTC"),
                "duration_minutes": 180.0,
            },
            {
                "started_at": pd.Timestamp("2026-08-02 02:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-02 03:15:00", tz="UTC"),
                "duration_minutes": 75.0,
            },
            {
                "started_at": pd.Timestamp("2026-08-02 12:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-02 16:30:00", tz="UTC"),
                "duration_minutes": 270.0,
            },
        ]
    )

    neighbor_starts = pd.DataFrame(
        [
            {"region": "Київська область", "started_at": pd.Timestamp("2026-08-01 09:30:00", tz="UTC")},
            {"region": "Чернігівська область", "started_at": pd.Timestamp("2026-08-01 14:15:00", tz="UTC")},
            {"region": "Київська область", "started_at": pd.Timestamp("2026-08-02 01:45:00", tz="UTC")},
            {"region": "Сумська область", "started_at": pd.Timestamp("2026-08-02 11:10:00", tz="UTC")},
        ]
    )

    return kyiv_alerts, neighbor_starts


def test_leakage_immunity_on_future_corruption(sample_data):
    """Features for T <= T_cut must remain bit-for-bit identical when future data is corrupted."""
    kyiv_alerts, neighbor_starts = sample_data
    t_cut = pd.Timestamp("2026-08-01 20:00:00", tz="UTC")
    grid = make_hourly_grid(pd.Timestamp("2026-08-01 00:00:00", tz="UTC"), t_cut)

    feats_orig = build_feature_matrix(grid, kyiv_alerts, neighbor_starts)

    future_fake_alerts = pd.DataFrame(
        [
            {
                "started_at": t_cut + pd.Timedelta(hours=i),
                "finished_at": t_cut + pd.Timedelta(hours=i, minutes=45),
                "duration_minutes": 45.0,
            }
            for i in range(1, 20)
        ]
    )
    corrupted_alerts = pd.concat([kyiv_alerts, future_fake_alerts], ignore_index=True)

    future_fake_neigh = pd.DataFrame(
        [
            {
                "region": "Київська область",
                "started_at": t_cut + pd.Timedelta(minutes=30 * i),
            }
            for i in range(1, 30)
        ]
    )
    corrupted_neigh = pd.concat([neighbor_starts, future_fake_neigh], ignore_index=True)

    feats_after_corruption = build_feature_matrix(grid, corrupted_alerts, corrupted_neigh)
    pd.testing.assert_frame_equal(feats_orig, feats_after_corruption)


def test_leakage_immunity_when_future_truncated(sample_data):
    """Features for T <= T_cut must match when all future records (> T_cut) are deleted."""
    kyiv_alerts, neighbor_starts = sample_data
    t_cut = pd.Timestamp("2026-08-01 20:00:00", tz="UTC")
    grid = make_hourly_grid(pd.Timestamp("2026-08-01 00:00:00", tz="UTC"), t_cut)

    feats_full = build_feature_matrix(grid, kyiv_alerts, neighbor_starts)

    truncated_alerts = kyiv_alerts[kyiv_alerts["started_at"] <= t_cut].copy()
    truncated_neigh = neighbor_starts[neighbor_starts["started_at"] <= t_cut].copy()

    feats_truncated = build_feature_matrix(grid, truncated_alerts, truncated_neigh)
    pd.testing.assert_frame_equal(feats_full, feats_truncated)


def test_leakage_ongoing_alert_future_masking():
    """If an alert started <= T and ends > T, changing its future finish time must NOT affect features at T."""
    t = pd.Timestamp("2026-08-01 12:00:00", tz="UTC")
    grid = pd.DatetimeIndex([t])
    neigh = pd.DataFrame(columns=["region", "started_at"])

    alerts_a = pd.DataFrame(
        [
            {
                "started_at": pd.Timestamp("2026-08-01 11:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 13:00:00", tz="UTC"),
                "duration_minutes": 120.0,
            }
        ]
    )
    alerts_b = pd.DataFrame(
        [
            {
                "started_at": pd.Timestamp("2026-08-01 11:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 20:00:00", tz="UTC"),
                "duration_minutes": 540.0,
            }
        ]
    )
    alerts_c = pd.DataFrame(
        [
            {
                "started_at": pd.Timestamp("2026-08-01 11:00:00", tz="UTC"),
                "finished_at": pd.NaT,
                "duration_minutes": np.nan,
            }
        ]
    )

    feats_a = build_feature_matrix(grid, alerts_a, neigh)
    feats_b = build_feature_matrix(grid, alerts_b, neigh)
    feats_c = build_feature_matrix(grid, alerts_c, neigh)

    pd.testing.assert_frame_equal(feats_a, feats_b)
    pd.testing.assert_frame_equal(feats_a, feats_c)

    assert feats_a.loc[t, "kyiv_is_active_at_T"] == 1.0
    assert feats_a.loc[t, "kyiv_active_duration_min_at_T"] == 60.0
    assert feats_a.loc[t, "kyiv_minutes_last_1h"] == 60.0


def test_single_extractor_matches_vectorized_matrix(sample_data):
    """Single timestamp extractor and vectorized matrix builder must yield identical features."""
    kyiv_alerts, neighbor_starts = sample_data
    grid = make_hourly_grid(
        pd.Timestamp("2026-08-01 00:00:00", tz="UTC"),
        pd.Timestamp("2026-08-02 18:00:00", tz="UTC"),
    )

    mat = build_feature_matrix(grid, kyiv_alerts, neighbor_starts)

    for t in grid[::4]:
        single = extract_single_timestamp_features(t, kyiv_alerts, neighbor_starts)
        vec = mat.loc[t].to_dict()
        for col in single:
            diff = abs(single[col] - vec[col])
            assert diff < 1e-11, f"Feature {col} mismatch at {t}: single={single[col]}, vec={vec[col]}"


def test_target_strict_interval_bounds():
    """Target Y_T in [T, T+1h) must only be 1 if an alert actually intersects [T, T+1h)."""
    alerts = pd.DataFrame(
        [
            {
                "started_at": pd.Timestamp("2026-08-01 10:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 11:59:59", tz="UTC"),
            },
            {
                "started_at": pd.Timestamp("2026-08-01 14:15:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 14:45:00", tz="UTC"),
            },
            {
                "started_at": pd.Timestamp("2026-08-01 17:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 18:00:00", tz="UTC"),
            },
        ]
    )

    grid = make_hourly_grid(
        pd.Timestamp("2026-08-01 11:00:00", tz="UTC"),
        pd.Timestamp("2026-08-01 18:00:00", tz="UTC"),
    )
    targets = compute_target(grid, alerts)

    assert targets.loc[pd.Timestamp("2026-08-01 11:00:00", tz="UTC")] == 1
    assert targets.loc[pd.Timestamp("2026-08-01 12:00:00", tz="UTC")] == 0
    assert targets.loc[pd.Timestamp("2026-08-01 13:00:00", tz="UTC")] == 0
    assert targets.loc[pd.Timestamp("2026-08-01 14:00:00", tz="UTC")] == 1
    assert targets.loc[pd.Timestamp("2026-08-01 15:00:00", tz="UTC")] == 0
    assert targets.loc[pd.Timestamp("2026-08-01 16:00:00", tz="UTC")] == 0
    assert targets.loc[pd.Timestamp("2026-08-01 17:00:00", tz="UTC")] == 1


def test_new_decay_features_immunity_to_future_bursts(sample_data):
    """Extreme future Kyiv alerts and East corridor bursts > t_cut must not change features <= t_cut."""
    kyiv_alerts, neighbor_starts = sample_data
    t_cut = pd.Timestamp("2026-08-01 20:00:00", tz="UTC")
    grid = make_hourly_grid(pd.Timestamp("2026-08-01 00:00:00", tz="UTC"), t_cut)

    feats_orig = build_feature_matrix(grid, kyiv_alerts, neighbor_starts)

    future_alerts = pd.concat(
        [
            kyiv_alerts,
            pd.DataFrame(
                [
                    {
                        "started_at": t_cut + pd.Timedelta(minutes=1),
                        "finished_at": t_cut + pd.Timedelta(minutes=601),
                        "duration_minutes": 600.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    future_neigh = pd.concat(
        [
            neighbor_starts,
            pd.DataFrame(
                [
                    {"region": "Чернігівська область", "started_at": t_cut + pd.Timedelta(seconds=1)},
                    {"region": "Сумська область", "started_at": t_cut + pd.Timedelta(minutes=10)},
                    {"region": "Полтавська область", "started_at": t_cut + pd.Timedelta(minutes=30)},
                ]
            ),
        ],
        ignore_index=True,
    )

    feats_corrupted = build_feature_matrix(grid, future_alerts, future_neigh)

    new_cols = ["kyiv_duration_decay_48h", "east_corridor_decay_12h", "kyiv_last_alert_dur_decay"]
    pd.testing.assert_frame_equal(feats_orig[new_cols], feats_corrupted[new_cols])
    pd.testing.assert_frame_equal(feats_orig, feats_corrupted)


def test_last_alert_dur_decay_zero_when_active_and_capped_when_quiet():
    """Ongoing alert must yield 0.0 for kyiv_last_alert_dur_decay; quiet state applies 360m cap."""
    t_active = pd.Timestamp("2026-08-01 12:00:00", tz="UTC")
    t_quiet = pd.Timestamp("2026-08-01 15:00:00", tz="UTC")
    empty_neigh = pd.DataFrame(columns=["region", "started_at"])

    closed_prior = {
        "started_at": pd.Timestamp("2026-08-01 01:00:00", tz="UTC"),
        "finished_at": pd.Timestamp("2026-08-01 09:00:00", tz="UTC"),  # 480 min -> capped at 360
        "duration_minutes": 480.0,
    }

    alerts_a = pd.DataFrame(
        [
            closed_prior,
            {
                "started_at": pd.Timestamp("2026-08-01 11:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 12:05:00", tz="UTC"),
                "duration_minutes": 65.0,
            },
        ]
    )
    alerts_b = pd.DataFrame(
        [
            closed_prior,
            {
                "started_at": pd.Timestamp("2026-08-01 11:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 22:00:00", tz="UTC"),
                "duration_minutes": 660.0,
            },
        ]
    )
    alerts_c = pd.DataFrame(
        [
            closed_prior,
            {
                "started_at": pd.Timestamp("2026-08-01 11:00:00", tz="UTC"),
                "finished_at": pd.NaT,
                "duration_minutes": np.nan,
            },
        ]
    )

    grid_act = pd.DatetimeIndex([t_active])
    feats_a = build_feature_matrix(grid_act, alerts_a, empty_neigh)
    feats_b = build_feature_matrix(grid_act, alerts_b, empty_neigh)
    feats_c = build_feature_matrix(grid_act, alerts_c, empty_neigh)

    pd.testing.assert_frame_equal(feats_a, feats_b)
    pd.testing.assert_frame_equal(feats_a, feats_c)
    assert feats_a.loc[t_active, "kyiv_last_alert_dur_decay"] == 0.0
    assert extract_single_timestamp_features(t_active, alerts_a, empty_neigh)["kyiv_last_alert_dur_decay"] == 0.0

    # When quiet (using only closed_prior, ended 6h ago at 09:00 -> decay factor 0.5)
    quiet_df = pd.DataFrame([closed_prior])
    feats_q = build_feature_matrix(pd.DatetimeIndex([t_quiet]), quiet_df, empty_neigh)
    expected_q = MAX_DECAY_ALERT_DUR_MIN * (0.5 ** (6.0 / 6.0))
    assert feats_q.loc[t_quiet, "kyiv_last_alert_dur_decay"] == pytest.approx(expected_q, abs=1e-11)
    assert extract_single_timestamp_features(t_quiet, quiet_df, empty_neigh)["kyiv_last_alert_dur_decay"] == pytest.approx(
        expected_q, abs=1e-11
    )


def test_east_corridor_decay_continuous_causal_window_and_region_filtering():
    """east_corridor_decay_12h must apply continuous exponential decay in [T-12h, T) for East regions."""
    t = pd.Timestamp("2026-08-01 18:00:00", tz="UTC")
    grid = pd.DatetimeIndex([t])
    empty_alerts = pd.DataFrame(columns=["started_at", "finished_at", "duration_minutes"])

    t1 = pd.Timestamp("2026-08-01 17:20:00", tz="UTC")  # 40 min ago = 2/3 h
    t2 = pd.Timestamp("2026-08-01 14:10:00", tz="UTC")  # 3h50m ago = 23/6 h
    neigh = pd.DataFrame(
        [
            {"region": "Сумська область", "started_at": t1},
            {"region": "Чернігівська область", "started_at": t2},
            # Non-east regions -> ignored
            {"region": "Житомирська область", "started_at": pd.Timestamp("2026-08-01 17:30:00", tz="UTC")},
            {"region": "Черкаська область", "started_at": pd.Timestamp("2026-08-01 17:45:00", tz="UTC")},
            # Outside [T-12h, T) -> ignored
            {"region": "Полтавська область", "started_at": pd.Timestamp("2026-08-01 05:59:59", tz="UTC")},
            {"region": "Полтавська область", "started_at": pd.Timestamp("2026-08-01 18:00:00", tz="UTC")},
            {"region": "Сумська область", "started_at": pd.Timestamp("2026-08-01 18:05:00", tz="UTC")},
        ]
    )

    mat = build_feature_matrix(grid, empty_alerts, neigh)
    single = extract_single_timestamp_features(t, empty_alerts, neigh)

    expected = (0.5 ** ((2.0 / 3.0) / 3.0)) + (0.5 ** ((23.0 / 6.0) / 3.0))
    assert mat.loc[t, "east_corridor_decay_12h"] == pytest.approx(expected, abs=1e-11)
    assert single["east_corridor_decay_12h"] == pytest.approx(expected, abs=1e-11)


def test_p0_3_far_past_and_future_neighbor_events_do_not_corrupt_matrix():
    """Neighbor events weeks before grid_start or after grid_end must not bleed across Series.shift."""
    grid = make_hourly_grid(
        pd.Timestamp("2026-08-01 00:00:00", tz="UTC"),
        pd.Timestamp("2026-08-01 06:00:00", tz="UTC"),
    )
    empty_alerts = pd.DataFrame(columns=["started_at", "finished_at", "duration_minutes"])
    neigh = pd.DataFrame(
        [
            {"region": "Київська область", "started_at": pd.Timestamp("2026-07-10 12:15:00", tz="UTC")},
            {"region": "Сумська область", "started_at": pd.Timestamp("2026-08-01 02:30:00", tz="UTC")},
            {"region": "Чернігівська область", "started_at": pd.Timestamp("2026-08-20 09:00:00", tz="UTC")},
        ]
    )

    mat = build_feature_matrix(grid, empty_alerts, neigh)
    for t in [grid[0], grid[3], grid[-1]]:
        single = extract_single_timestamp_features(t, empty_alerts, neigh)
        for col in single:
            assert mat.loc[t, col] == pytest.approx(single[col], abs=1e-11)


def test_p0_4a_exact_hour_boundary_single_equals_matrix():
    """Neighbor starts exactly at T - 1h or T must obey [T - W, T) in both extractors."""
    t = pd.Timestamp("2026-08-01 18:00:00", tz="UTC")
    empty_alerts = pd.DataFrame(columns=["started_at", "finished_at", "duration_minutes"])
    neigh = pd.DataFrame(
        [
            {"region": "Київська область", "started_at": pd.Timestamp("2026-08-01 17:00:00", tz="UTC")},
            {"region": "Київська область", "started_at": pd.Timestamp("2026-08-01 18:00:00", tz="UTC")},
        ]
    )

    mat = build_feature_matrix(pd.DatetimeIndex([t]), empty_alerts, neigh)
    single = extract_single_timestamp_features(t, empty_alerts, neigh)

    assert single["neighbor_starts_last_1h"] == 1.0
    assert single["kyiv_oblast_starts_last_1h"] == 1.0
    assert single["neighbor_hours_since_last_start"] == 0.0
    for col in single:
        assert mat.loc[t, col] == pytest.approx(single[col], abs=1e-11)


def test_p0_4b_arbitrary_minute_and_irregular_grid_single_equals_matrix():
    """Sub-hourly and irregular timestamps must yield exact parity across all 23 features."""
    alerts = pd.DataFrame(
        [
            {
                "started_at": pd.Timestamp("2026-08-01 17:45:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 18:15:30", tz="UTC"),
                "duration_minutes": 30.5,
            },
            {
                "started_at": pd.Timestamp("2026-08-01 19:00:00", tz="UTC"),
                "finished_at": pd.NaT,
                "duration_minutes": np.nan,
            },
        ]
    )
    neigh = pd.DataFrame(
        [
            {"region": "Сумська область", "started_at": pd.Timestamp("2026-08-01 18:10:00", tz="UTC")},
            {"region": "Київська область", "started_at": pd.Timestamp("2026-08-01 18:40:00", tz="UTC")},
        ]
    )
    irregular_grid = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-08-01 18:30:00", tz="UTC"),
            pd.Timestamp("2026-08-01 18:45:15", tz="UTC"),
            pd.Timestamp("2026-08-01 19:12:40", tz="UTC"),
        ]
    )

    mat = build_feature_matrix(irregular_grid, alerts, neigh)
    for t in irregular_grid:
        single = extract_single_timestamp_features(t, alerts, neigh)
        for col in single:
            assert mat.loc[t, col] == pytest.approx(single[col], abs=1e-11)


def test_p1_28_features_spatial_and_onset_rate_14d_uniform_vs_single(sample_data):
    """Verify all 28 features, fast uniform 1h onset rate parity, and spatial corridor counts."""
    kyiv_alerts, neighbor_starts = sample_data
    grid = make_hourly_grid(
        pd.Timestamp("2026-08-01 00:00:00", tz="UTC"),
        pd.Timestamp("2026-08-02 18:00:00", tz="UTC"),
    )
    mat = build_feature_matrix(grid, kyiv_alerts, neighbor_starts)
    assert len(FEATURE_COLUMNS) == 28
    assert list(mat.columns) == FEATURE_COLUMNS

    # Uniform fast path must match general single extractor on every single hour
    for t in grid:
        single = extract_single_timestamp_features(t, kyiv_alerts, neighbor_starts)
        assert mat.loc[t, "kyiv_onset_rate_14d"] == pytest.approx(
            single["kyiv_onset_rate_14d"], abs=1e-13
        )

    # Check spatial features at 2026-08-01 15:00 (neighbor starts: 09:30 Kyiv obl, 14:15 Chernihiv)
    t_chk = pd.Timestamp("2026-08-01 15:00:00", tz="UTC")
    assert mat.loc[t_chk, "kyiv_oblast_hours_since_last_start"] == pytest.approx(5.5)
    assert mat.loc[t_chk, "east_corridor_hours_since_last_start"] == pytest.approx(0.75)
    assert mat.loc[t_chk, "west_south_starts_last_3h"] == 0.0
    assert mat.loc[t_chk, "neighbor_distinct_regions_3h"] == 1.0

    # When no East event yet -> capped at CAP_HOURS_SINCE_EVENT
    t_early = pd.Timestamp("2026-08-01 10:00:00", tz="UTC")
    assert mat.loc[t_early, "east_corridor_hours_since_last_start"] == CAP_HOURS_SINCE_EVENT


def test_nested_overlapping_kyiv_alerts_single_equals_matrix():
    """Overlapping/nested Kyiv alert intervals must yield exact parity and <=60m per hour."""
    alerts = pd.DataFrame(
        [
            {
                "started_at": pd.Timestamp("2026-08-01 10:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 15:00:00", tz="UTC"),
                "duration_minutes": 300.0,
            },
            {
                "started_at": pd.Timestamp("2026-08-01 11:00:00", tz="UTC"),
                "finished_at": pd.Timestamp("2026-08-01 12:00:00", tz="UTC"),
                "duration_minutes": 60.0,
            },
        ]
    )
    empty_neigh = pd.DataFrame(columns=["region", "started_at"])
    grid = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-08-01 09:00:00", tz="UTC"),
            pd.Timestamp("2026-08-01 11:30:00", tz="UTC"),
            pd.Timestamp("2026-08-01 12:00:00", tz="UTC"),
            pd.Timestamp("2026-08-01 13:00:00", tz="UTC"),
            pd.Timestamp("2026-08-01 15:30:00", tz="UTC"),
        ]
    )

    mat = build_feature_matrix(grid, alerts, empty_neigh)
    # 13:00: nested 11:00-12:00 ended, outer 10:00-15:00 MUST STILL BE ACTIVE!
    assert mat.loc[pd.Timestamp("2026-08-01 13:00:00", tz="UTC"), "kyiv_is_active_at_T"] == 1.0
    assert (mat["kyiv_minutes_last_1h"] <= 60.0 + 1e-9).all()

    for t in grid:
        single = extract_single_timestamp_features(t, alerts, empty_neigh)
        for col in single:
            assert mat.loc[t, col] == pytest.approx(single[col], abs=1e-11)
