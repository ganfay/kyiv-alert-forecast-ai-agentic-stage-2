"""Tests for OOF recalibration, Kyiv-only fallback, production refit, backtest and housekeeping."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.fetcher import prune_snapshots
from src.data.parser import (
    NEIGHBOR_REGIONS,
    _coerce_bool_series,
    parse_volunteer_neighbor_alerts,
    volunteer_dataset_cutoff,
)
from src.features.builder import FEATURE_COLUMNS, NEIGHBOR_FEATURE_COLUMNS
from src.models import (
    AlertContinuationModel,
    CalibratedLightGBM,
    ContinuationLogisticModel,
    PlattCalibrator,
    RegimeAwareCalibrator,
)
from src.models.lgbm import CALIB_SHRINK_GRID, CALIB_SLOPE_GRID, temporal_oof_raw
import src.train_and_evaluate as tae

from tests.test_cli_and_service import _setup_fixture_workspace

TINY_PARAMS = [{"n_estimators": 10, "learning_rate": 0.1, "num_leaves": 4, "max_depth": 2, "min_child_samples": 5}]


def _synthetic_matrix(n_hours: int = 24 * 140, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n_hours, freq="1h", tz="UTC")
    X = pd.DataFrame({c: rng.random(n_hours) for c in FEATURE_COLUMNS}, index=idx)
    X["kyiv_is_active_at_T"] = (rng.random(n_hours) < 0.3).astype(float)
    X["kyiv_onset_rate_14d"] = 0.05 + 0.2 * rng.random(n_hours)
    logit = -1.0 + 2.0 * X["kyiv_minutes_last_3h"].to_numpy()
    y = pd.Series((rng.random(n_hours) < 1 / (1 + np.exp(-logit))).astype(int), index=idx)
    return X, y


def test_temporal_oof_raw_covers_only_last_blocks_out_of_time():
    X, y = _synthetic_matrix()
    feats = ["kyiv_minutes_last_3h", "hour_sin"]
    oof, mask = temporal_oof_raw(X, y, feats, TINY_PARAMS[0], n_blocks=3, block_hours=24 * 14)
    covered = X.index[mask]
    assert mask.sum() == 3 * 24 * 14
    assert covered.min() == X.index.max() + pd.Timedelta(hours=1) - pd.Timedelta(hours=3 * 24 * 14)
    assert np.all(np.isnan(oof[~mask]))
    assert np.all((oof[mask] > 0) & (oof[mask] < 1))


def test_onset_refit_recalibrates_on_oof_and_exclude_cols():
    X, y = _synthetic_matrix()
    split = X.index[-24 * 28]
    tr, va = X.index < split, X.index >= split
    m = CalibratedLightGBM(exclude_cols=NEIGHBOR_FEATURE_COLUMNS)
    res = m.fit_and_tune(X[tr], y[tr], X[va], y[va], param_candidates=TINY_PARAMS)
    assert res["refit_on_val"] is True
    assert not set(NEIGHBOR_FEATURE_COLUMNS) & set(m.feature_names_)
    assert isinstance(m.calibrator_, RegimeAwareCalibrator) and m.calibrator_.is_fitted_
    assert m.calibrator_.slope in CALIB_SLOPE_GRID and m.calibrator_.shrinkage in CALIB_SHRINK_GRID
    p = m.predict_proba(X[va])
    assert np.all((p > 0) & (p < 1))


def test_continuation_refit_replaces_val_platt_calibrator(monkeypatch):
    X, y = _synthetic_matrix(seed=3)
    split = X.index[-24 * 28]
    tr, va = X.index < split, X.index >= split
    fitted = []
    orig_fit = PlattCalibrator.fit

    def spy_fit(self, probs, yy):
        fitted.append(len(probs))
        return orig_fit(self, probs, yy)

    monkeypatch.setattr(PlattCalibrator, "fit", spy_fit)
    m = AlertContinuationModel()
    m.fit_and_tune(X[tr], y[tr], X[va], y[va], param_candidates=TINY_PARAMS)
    if m.calibrator_ is not None:
        # First fit on Val rows, second on OOF rows after the Train + Val refit
        assert len(fitted) >= 2
        assert fitted[-1] != fitted[0]


def test_continuation_logistic_fits_on_active_rows_only():
    X, y = _synthetic_matrix(seed=5)
    m = ContinuationLogisticModel(exclude_cols=NEIGHBOR_FEATURE_COLUMNS).fit(X, y)
    assert "kyiv_is_active_at_T" not in m.feature_names_
    assert not set(NEIGHBOR_FEATURE_COLUMNS) & set(m.feature_names_)
    p = m.predict_proba(X.head(50))
    assert p.shape == (50,) and np.all((p > 0) & (p < 1))


def test_coerce_bool_handles_strings_and_missing(tmp_path: Path):
    s = pd.Series([True, False, "True", "false", "FALSE", "1", "0", None, np.nan, "garbage"])
    assert _coerce_bool_series(s, default=True).tolist() == [
        True, False, True, False, False, True, False, True, True, True,
    ]
    csv = tmp_path / "v.csv"
    csv.write_text(
        "region,started_at,finished_at,naive\n"
        "Київська область,2026-11-13 01:00:00+00:00,2026-11-13 01:40:00+00:00,false\n",
        encoding="utf-8",
    )
    df = parse_volunteer_neighbor_alerts(csv)
    assert not bool(df["naive"].iloc[0])
    assert df["finished_at"].notna().iloc[0]


def test_volunteer_cutoff_uses_all_regions_and_ignores_naive_ends(tmp_path: Path):
    csv = tmp_path / "v.csv"
    csv.write_text(
        "region,started_at,finished_at,naive\n"
        "Київська область,2026-11-13 01:00:00+00:00,2026-11-13 01:40:00+00:00,False\n"
        "Харківська область,2026-11-13 05:00:00+00:00,2026-11-13 05:30:00+00:00,True\n"
        "Донецька область,2026-11-13 04:00:00+00:00,2026-11-13 04:45:00+00:00,False\n",
        encoding="utf-8",
    )
    assert "Харківська область" not in NEIGHBOR_REGIONS
    assert volunteer_dataset_cutoff(csv) == pd.Timestamp("2026-11-13 05:00:00", tz="UTC")


def test_prune_snapshots_keeps_newest(tmp_path: Path):
    for i in range(5):
        (tmp_path / f"stats_2026111{i}T000000Z.html").write_text("x", encoding="utf-8")
    assert prune_snapshots(tmp_path, keep=2) == 3
    assert sorted(p.name for p in tmp_path.glob("stats_*.html")) == [
        "stats_20261113T000000Z.html",
        "stats_20261114T000000Z.html",
    ]
    assert prune_snapshots(tmp_path, keep=0) == 0


def _add_kyiv_only_models(svc):
    """Mark Kyiv-only twins by copying the fixture models with a recognizable attribute."""
    for src_name, dst_name in (
        ("lightgbm_calibrated.joblib", "lightgbm_calibrated_kyiv_only.joblib"),
        ("continuation_lightgbm.joblib", "continuation_lightgbm_kyiv_only.joblib"),
    ):
        model = joblib.load(svc.models_dir / src_name)
        model.variant_tag = "kyiv_only"
        joblib.dump(model, svc.models_dir / dst_name)


def test_service_uses_full_model_when_neighbors_are_fresh(tmp_path: Path):
    svc = _setup_fixture_workspace(tmp_path)
    _add_kyiv_only_models(svc)
    # Fixture volunteer data is complete up to 03:20Z (verified all-clear), T = 03:10Z
    res = svc.predict("2026-11-13 03:10:00+00:00", offline=True)
    assert res.model_variant == "full"
    assert res.freshness.neighbor_data_lag_hours == pytest.approx(0.0)
    assert not any("eTryvoga" in w for w in res.warnings)


def test_service_falls_back_to_kyiv_only_when_neighbors_lag(tmp_path: Path):
    svc = _setup_fixture_workspace(tmp_path)
    _add_kyiv_only_models(svc)
    svc.volunteer_path.write_text(
        "region,started_at,finished_at,naive\n"
        "Сумська область,2026-11-12 15:00:00+00:00,2026-11-12 15:30:00+00:00,True\n",
        encoding="utf-8",
    )
    res = svc.predict("2026-11-13 03:10:00+00:00", offline=True)
    assert res.model_variant == "kyiv_only"
    assert res.freshness.neighbor_data_lag_hours == pytest.approx(12.1667, abs=1e-3)
    assert any("лише за даними Києва" in w for w in res.warnings)
    d = res.to_dict()
    assert d["model_variant"] == "kyiv_only"
    assert d["data_freshness"]["neighbor_data_lag_hours"] == pytest.approx(12.17, abs=0.01)


def test_service_warns_when_kyiv_only_models_missing(tmp_path: Path):
    svc = _setup_fixture_workspace(tmp_path)
    svc.volunteer_path.write_text(
        "region,started_at,finished_at,naive\n"
        "Сумська область,2026-11-12 15:00:00+00:00,2026-11-12 15:30:00+00:00,True\n",
        encoding="utf-8",
    )
    res = svc.predict("2026-11-13 03:10:00+00:00", offline=True)
    assert res.model_variant == "full"
    assert any("Kyiv-only модель відсутня" in w for w in res.warnings)


def test_service_warns_about_gap_after_snapshot(tmp_path: Path):
    svc = _setup_fixture_workspace(tmp_path)
    res = svc.predict("2026-11-13 03:15:00+00:00", offline=True)  # snapshot 03:12:21Z
    assert any("старіший за T" in w for w in res.warnings)


# ---------------------------------------------------------------------------
# End-to-end training / backtest on a synthetic history (no network)
# ---------------------------------------------------------------------------


def _synthetic_history(days: int = 260, seed: int = 11):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2022-03-01", tz="UTC")
    hours = pd.date_range(start, periods=days * 24, freq="1h", tz="UTC")
    rows = []
    t_busy = pd.Timestamp.min.tz_localize("UTC")
    for h in hours:
        if h < t_busy or rng.random() > 0.06:
            continue
        st = h + pd.Timedelta(minutes=int(rng.integers(0, 60)))
        dur = pd.Timedelta(minutes=int(rng.integers(5, 150)))
        rows.append({"started_at": st, "finished_at": st + dur, "duration_minutes": dur.total_seconds() / 60})
        t_busy = st + dur + pd.Timedelta(minutes=10)
    alerts = pd.DataFrame(rows)
    n_neigh = days * 8
    neigh = pd.DataFrame(
        {
            "region": rng.choice(NEIGHBOR_REGIONS, size=n_neigh),
            "started_at": start + pd.to_timedelta(np.sort(rng.random(n_neigh)) * days * 24, unit="h"),
        }
    )
    neigh["started_at"] = neigh["started_at"].dt.floor("s")
    snap_ts = start + pd.Timedelta(days=days)
    return alerts, neigh.sort_values("started_at").reset_index(drop=True), snap_ts


@pytest.fixture
def synthetic_pipeline(monkeypatch):
    alerts, neigh, snap_ts = _synthetic_history()

    def fake_load(refresh=False, snapshots_dir=None, volunteer_path=None, progress_callback=None):
        return Path("stats_synthetic.html"), snap_ts, alerts, neigh

    small_grid = [
        {"n_estimators": 15, "learning_rate": 0.1, "num_leaves": 7, "max_depth": 3, "min_child_samples": 50}
    ]
    orig_onset = CalibratedLightGBM.fit_and_tune
    orig_cont = AlertContinuationModel.fit_and_tune
    monkeypatch.setattr(
        CalibratedLightGBM, "fit_and_tune",
        lambda self, *a, **k: orig_onset(self, *a, param_candidates=small_grid),
    )
    monkeypatch.setattr(
        AlertContinuationModel, "fit_and_tune",
        lambda self, *a, **k: orig_cont(self, *a, param_candidates=small_grid),
    )
    monkeypatch.setattr(tae, "load_datasets", fake_load)
    return snap_ts


def test_run_training_production_refit_serves_all_data(tmp_path: Path, synthetic_pipeline):
    md = tae.run_training(reports_dir=tmp_path, quiet=True)
    models_dir = tmp_path / "models"
    for fname in tae.SERVED_MODEL_FILES.values():
        assert (models_dir / fname).exists(), fname
    assert md["production_refit"] is True
    # Served models cover the evaluation Test window too
    assert pd.Timestamp(md["served_trained_until"]) == pd.Timestamp(md["test_end"])
    assert pd.Timestamp(md["served_trained_until"]) > pd.Timestamp(md["test_start"])

    md2 = tae.run_training(reports_dir=tmp_path / "noprod", quiet=True, production_refit=False)
    assert pd.Timestamp(md2["served_trained_until"]) == pd.Timestamp(md2["test_start"])


def test_run_backtest_rolls_windows_without_overlap(tmp_path: Path, synthetic_pipeline):
    summary = tae.run_backtest(n_windows=3, window_days=7, reports_dir=tmp_path, quiet=True)
    assert summary["n_windows"] == 3
    wins = summary["windows"]
    for newer, older in zip(wins, wins[1:]):
        assert older["test_end"] == newer["test_start"]
    onset = summary["summary_new_alert_onset"]
    assert {"LightGBM", "LightGBM_KyivOnly", "LogisticRegression", "RollingClimatology"} <= set(onset)
    assert onset["RollingClimatology"]["mean_bss_vs_rolling"] == 0.0
    assert (tmp_path / "backtest.json").exists()
