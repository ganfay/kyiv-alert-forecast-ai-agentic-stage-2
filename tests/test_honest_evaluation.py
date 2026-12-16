"""Tests that break if somebody makes the evaluation flattering, or the live forecast blind.

Each evaluation test corresponds to one deliberate mistake (tuning on Test, look-ahead in the
reference, swapped subsets, wrong sign, ...) that the earlier test suite did not notice.
"""

from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import requests

from src.data.parser import parse_kyiv_digital_html, parse_volunteer_neighbor_starts
from src.features.builder import FEATURE_COLUMNS, NEIGHBOR_FEATURE_COLUMNS, extract_single_timestamp_features
from src.models import DurationTableBaseline, RegimeAwareCalibrator
import src.models.lgbm as lgbm_module
from src.models.registry import (
    CONTINUATION_FILE,
    MODEL_SCHEMA,
    ONSET_FILE,
    SERVED_MODEL_FILES,
    library_versions,
)
from src.service import AlertForecastService, ModelNotReadyError
from src.skill import pooled_skill, skill_table
import src.train_and_evaluate as tae
from tests.test_cli_and_service import _setup_fixture_workspace
from tests.test_fixes_v03 import synthetic_pipeline  # noqa: F401  (pytest fixture)

UTC = timezone.utc


# --- splits -------------------------------------------------------------------------------


@pytest.fixture
def suite_calls(monkeypatch):
    """Record which hours every model fit and every evaluation has seen."""
    fits, evals = [], []
    fit, evaluate = tae.fit_model_suite, tae.evaluate_suite

    def spy_fit(X_tr, y_tr, yc_tr, X_va, y_va, yc_va):
        fits.append((X_tr.index, X_va.index))
        models, tuning = fit(X_tr, y_tr, yc_tr, X_va, y_va, yc_va)
        for name in SERVED_MODEL_FILES:
            models[name].fit_number = len(fits)
        return models, tuning

    def spy_evaluate(models, X_te, *args):
        evals.append(X_te.index)
        return evaluate(models, X_te, *args)

    monkeypatch.setattr(tae, "fit_model_suite", spy_fit)
    monkeypatch.setattr(tae, "evaluate_suite", spy_evaluate)
    return fits, evals


def _assert_chronological(train, val, test):
    assert train.max() < val.min()
    assert val.max() < test.min()


def test_backtest_never_tunes_on_its_test_window(tmp_path, synthetic_pipeline, suite_calls):
    fits, evals = suite_calls
    summary = tae.run_backtest(n_windows=3, window_days=7, reports_dir=tmp_path, quiet=True)
    assert len(fits) == len(evals) == 3
    for (train, val), test in zip(fits, evals):
        _assert_chronological(train, val, test)

    pooled = summary["pooled_skill"]["new_alert_onset_vs_rolling_14d"]
    assert set(pooled) >= {"LogisticRegression_KyivOnly", "LightGBM"}
    assert pooled["LightGBM"]["all_windows"]["n_hours"] == sum(
        w["new_alert_onset"]["LightGBM"]["n_samples"] for w in summary["windows"]
    )


def test_training_scores_old_models_but_serves_the_refit(tmp_path, synthetic_pipeline, suite_calls):
    fits, evals = suite_calls
    meta = tae.run_training(reports_dir=tmp_path, quiet=True)
    (train, val), (train_full, val_full) = fits
    _assert_chronological(train, val, evals[0])
    assert val_full.max() >= evals[0].max()  # the second fit uses everything
    assert val_full.max() + pd.Timedelta(hours=1) == pd.Timestamp(meta["served_trained_until"])
    for fname in SERVED_MODEL_FILES.values():
        assert joblib.load(tmp_path / "models" / fname).fit_number == 2, fname


def test_oof_blocks_are_predicted_by_models_trained_strictly_before(monkeypatch):
    seen = []

    class FakeModel:
        def fit(self, X, y):
            self.last = X.index.max()
            return self

        def predict_proba(self, X):
            seen.append((self.last, X.index.min()))
            return np.full((len(X), 2), 0.5)

    monkeypatch.setattr(lgbm_module, "_make_lgbm", lambda *a: FakeModel())
    idx = pd.date_range("2026-01-01", periods=1000, freq="1h", tz="UTC")
    X = pd.DataFrame({"a": np.arange(1000.0)}, index=idx)
    y = pd.Series(np.arange(1000) % 2, index=idx)
    _, mask = lgbm_module.temporal_oof_raw(X, y, ["a"], {}, n_blocks=3, block_hours=200)
    assert len(seen) == 3 and mask.sum() == 600
    assert all(trained_until < predicted_from for trained_until, predicted_from in seen)


def test_refit_model_gets_a_calibrator_for_its_own_scores(monkeypatch):
    """After the Train + Val refit the calibrator must be rebuilt from out-of-time scores."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2026-01-01", periods=900, freq="1h", tz="UTC")
    X = pd.DataFrame({c: rng.random(900) for c in FEATURE_COLUMNS}, index=idx)
    X["kyiv_is_active_at_T"] = 0.0
    X["kyiv_onset_rate_14d"] = rng.uniform(0.05, 0.3, 900)
    y = pd.Series((rng.random(900) < 0.2).astype(int), index=idx)
    monkeypatch.setattr(
        lgbm_module, "temporal_oof_raw", lambda X, *a, **k: (np.full(len(X), 0.42), np.ones(len(X), dtype=bool))
    )
    model = lgbm_module.CalibratedLightGBM()
    model.fit_and_tune(
        X[:700], y[:700], X[700:], y[700:],
        param_candidates=[{"n_estimators": 5, "num_leaves": 4, "max_depth": 2, "min_child_samples": 20}],
    )
    assert isinstance(model.calibrator_, RegimeAwareCalibrator)
    assert model.calibrator_.expect_reg_.predict([[0.1]])[0] == pytest.approx(0.42)


# --- references and scores ----------------------------------------------------------------


def test_rolling_continuation_rate_does_not_see_the_current_hour():
    idx = pd.date_range("2026-01-01", periods=60, freq="1h", tz="UTC")
    df = pd.DataFrame({"kyiv_is_active_at_T": 1.0, "target_cont": np.arange(60) % 2}, index=idx)
    flipped = df.copy()
    flipped.iloc[40, 1] = 1 - flipped.iloc[40, 1]
    before = tae.rolling_continuation_rate(df, fallback=0.5)
    after = tae.rolling_continuation_rate(flipped, fallback=0.5)
    assert after.iloc[40] == before.iloc[40]
    assert after.iloc[41] != before.iloc[41]


def test_metrics_have_the_right_sign():
    y = np.array([0, 1, 0, 1])
    good = tae.compute_metrics(y, np.array([0.1, 0.9, 0.1, 0.9]), climatology_brier=0.25, rolling_clim_brier=0.25)
    bad = tae.compute_metrics(y, np.array([0.9, 0.1, 0.9, 0.1]), climatology_brier=0.25, rolling_clim_brier=0.25)
    assert good["bss_vs_rolling_clim"] == pytest.approx(0.96)
    assert good["brier_skill_score"] == pytest.approx(0.96)
    assert bad["bss_vs_rolling_clim"] < 0


def test_onset_and_continuation_are_scored_on_their_own_hours(synthetic_pipeline):
    _, snap_ts, alerts, neighbors = tae.load_datasets()
    end = snap_ts.floor("h")
    df = tae.build_dataset(alerts, neighbors, end - pd.Timedelta(days=90), end, snap_ts)
    train, val, test = df[:-1000], df[-1000:-500], df[-500:]
    models, _ = tae.fit_model_suite(*tae._xy(train), *tae._xy(val))
    ev = tae.evaluate_suite(models, *tae._xy(test), tae.rolling_continuation_rate(df, 0.5))

    quiet = test[test["kyiv_is_active_at_T"] == 0]
    active = test[test["kyiv_is_active_at_T"] == 1]
    onset, cont = ev["new_alert_onset"]["LightGBM"], ev["alert_continuation_1h"]["ContinuationLightGBM"]
    assert onset["n_samples"] == len(quiet) and cont["n_samples"] == len(active)
    assert onset["positive_rate"] == pytest.approx(quiet["target"].mean(), abs=1e-4)
    assert cont["positive_rate"] == pytest.approx(active["target_cont"].mean(), abs=1e-4)


def test_pooled_skill_weights_hours_not_windows():
    idx = pd.date_range("2026-01-01", periods=24 * 7 * 8, freq="1h", tz="UTC")
    y = pd.Series(np.tile([0.0, 1.0], len(idx) // 2), index=idx)
    ref = pd.Series(0.5, index=idx)
    assert pooled_skill(y, ref, ref, rounds=200)["bss"] == 0.0
    better = pooled_skill(y, y * 0.8 + 0.1, ref, rounds=200)
    assert better["bss"] == pytest.approx(0.96) and better["proven"] is True
    assert pooled_skill(y, 1 - y, ref, rounds=200)["bss"] < 0

    # one perfect hour in window 1 must not outweigh 1343 useless hours in window 0
    p = ref.copy()
    p.iloc[-1] = y.iloc[-1]
    frame = pd.DataFrame({"y": y, "ref": ref, "m": p, "window": 0})
    frame.iloc[-1, 3] = 1
    table = skill_table(frame, ["ref", "m"], "y", "ref", latest_windows=1, rounds=200)
    assert set(table) == {"m"}
    assert 0 < table["m"]["all_windows"]["bss"] < 0.01
    assert table["m"]["latest_1_windows"]["bss"] == 0.0


def test_duration_table_learns_rates_by_alert_age():
    idx = pd.date_range("2026-01-01", periods=400, freq="1h", tz="UTC")
    X = pd.DataFrame(
        {"kyiv_is_active_at_T": 1.0, "kyiv_active_duration_min_at_T": np.where(np.arange(400) % 2, 10.0, 200.0)},
        index=idx,
    )
    y = pd.Series(np.arange(400) % 2, index=idx)
    short, long = DurationTableBaseline().fit(X, y).predict_proba(X.iloc[[1, 0]])
    assert short > 0.95 and long < 0.05


# --- live service -------------------------------------------------------------------------


def _write_metadata(svc, **changes):
    meta = {
        "model_schema": MODEL_SCHEMA,
        "library_versions": library_versions(),
        "served_trained_until": "2026-11-13T00:00:00+00:00",
    } | changes
    (svc.models_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")


T = "2026-11-13 02:30:00+00:00"
NOW = datetime(2026, 11, 13, 3, 12, tzinfo=UTC)


def test_served_models_ignore_the_late_neighbor_feed(tmp_path, synthetic_pipeline):
    tae.run_training(reports_dir=tmp_path, quiet=True)
    for fname in (ONSET_FILE, CONTINUATION_FILE):
        used = set(joblib.load(tmp_path / "models" / fname).feature_names_)
        assert used and used.isdisjoint(NEIGHBOR_FEATURE_COLUMNS), fname


def test_healthy_setup_has_no_warnings(tmp_path: Path):
    svc = _setup_fixture_workspace(tmp_path)
    _write_metadata(svc)
    assert svc.predict(T, offline=True, now_utc=NOW).warnings == []


def test_old_models_are_reported(tmp_path: Path):
    svc = _setup_fixture_workspace(tmp_path)
    _write_metadata(svc, served_trained_until="2026-11-01T00:00:00+00:00")
    assert any("12-денної" in w for w in svc.predict(T, offline=True, now_utc=NOW).warnings)


def test_moment_from_training_data_is_reported(tmp_path: Path):
    svc = _setup_fixture_workspace(tmp_path)
    _write_metadata(svc, served_trained_until="2026-11-13T03:00:00+00:00")
    assert any("уже бачила" in w for w in svc.predict(T, offline=True, now_utc=NOW).warnings)


def test_models_from_another_schema_or_library_are_caught(tmp_path: Path):
    svc = _setup_fixture_workspace(tmp_path)
    _write_metadata(svc, library_versions=library_versions() | {"numpy": "1.0"})
    assert any("numpy 1.0" in w for w in svc.predict(T, offline=True, now_utc=NOW).warnings)
    _write_metadata(svc, model_schema=MODEL_SCHEMA - 1)
    with pytest.raises(ModelNotReadyError):
        svc.predict(T, offline=True, now_utc=NOW)


@pytest.mark.parametrize("last_row, expected", [
    ("<tr><td>05:00 10.11.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>", "тривога триває вже"),
    ("<tr><td>05:00 01.11.26</td><td>🟢 Відбій тривоги</td><td></td></tr>"
     "<tr><td>04:00 01.11.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>", "Остання тривога в даних"),
])
def test_fresh_download_with_stuck_content_is_reported(tmp_path: Path, last_row, expected):
    """File age says "just downloaded"; only the content shows that the source stopped."""
    svc = _setup_fixture_workspace(tmp_path)
    next(svc.snapshots_dir.glob("*.html")).write_text(f"<table>{last_row}</table>", encoding="utf-8")
    assert any(expected in w for w in svc.predict(T, offline=True, now_utc=NOW).warnings)


def test_status_lists_every_missing_served_file(tmp_path: Path):
    svc = _setup_fixture_workspace(tmp_path)
    assert svc.status().models_ready is True
    (svc.models_dir / CONTINUATION_FILE).unlink()
    st = svc.status()
    assert st.models_ready is False and st.missing_models == [CONTINUATION_FILE]


# --- sources and training data --------------------------------------------------------------


def test_changed_page_format_fails_loudly():
    good = "<tr><td>03:00 13.11.26</td><td>🟢 Відбій тривоги</td><td></td></tr>"
    with pytest.raises(ValueError, match="format has changed"):
        parse_kyiv_digital_html(f"<table>{good}<tr><td>2026-11-13 02:00</td><td>🔴 Повітряна тривога!</td></tr></table>")
    with pytest.raises(ValueError, match="format has changed"):
        parse_kyiv_digital_html(f"<table>{good}<tr><td>02:00 13.11.26</td><td>🔴 Тривога!</td></tr></table>")


def test_renamed_region_is_logged(tmp_path: Path, caplog):
    path = tmp_path / "v.csv"
    path.write_text("region,started_at\nКиївська обл.,2026-11-13 01:00:00+00:00\n", encoding="utf-8")
    parse_volunteer_neighbor_starts(path)
    assert "Київська область" in caplog.text


def test_train_command_asks_for_fresh_data(tmp_path: Path, monkeypatch):
    from src.cli import TRAIN_DATA_MAX_AGE_SECONDS, main

    svc = _setup_fixture_workspace(tmp_path)
    calls = []
    monkeypatch.setattr("src.cli.run_training", lambda **k: calls.append(k["max_age_seconds"]))
    main(["train"], service=svc)
    main(["train", "--offline"], service=svc)
    assert calls == [TRAIN_DATA_MAX_AGE_SECONDS, None]


def test_dataset_loader_passes_the_age_limit_to_the_fetcher(monkeypatch):
    seen = {}

    def fake_sync(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr(tae, "sync_datasets", fake_sync)
    with pytest.raises(RuntimeError, match="stop here"):
        tae.load_datasets(max_age_seconds=5.0)
    assert seen["kyiv_max_age_seconds"] == seen["volunteer_max_age_seconds"] == 5.0


# --- from training to the live answer -------------------------------------------------------


@pytest.fixture
def trained_service(tmp_path, synthetic_pipeline):
    """Real training on synthetic history, then the real service on the files it saved."""
    _, snap_ts, alerts, _ = tae.load_datasets()
    tae.run_training(reports_dir=tmp_path / "reports", quiet=True)
    rows = []
    for a in alerts.itertuples():
        for ts, text in ((a.started_at, "🔴 Повітряна тривога!"), (a.finished_at, "🟢 Відбій тривоги")):
            rows.append(f"<tr><td>{ts.tz_convert('Europe/Kyiv'):%H:%M %d.%m.%y}</td><td>{text}</td><td></td></tr>")
    snaps = tmp_path / "snapshots"
    snaps.mkdir()
    (snaps / f"stats_{snap_ts:%Y%m%dT%H%M%SZ}.html").write_text("<table>" + "".join(rows[::-1]) + "</table>", "utf-8")
    svc = AlertForecastService(
        snapshots_dir=snaps, volunteer_path=tmp_path / "missing.csv",
        models_dir=tmp_path / "reports" / "models", metrics_path=tmp_path / "reports" / "metrics_test.json",
    )
    return svc, snap_ts, alerts


def test_training_output_drives_the_live_forecast_without_neighbor_file(trained_service):
    svc, snap_ts, alerts = trained_service
    now = snap_ts.to_pydatetime()
    onset, cont = (joblib.load(svc.models_dir / f) for f in (ONSET_FILE, CONTINUATION_FILE))
    assert type(onset).__name__ == "LogisticRegressionModel"
    assert type(cont).__name__ == "ContinuationLogisticModel"
    assert onset.calibrator_ is not None

    last = alerts.iloc[-5]
    quiet = svc.predict(last.started_at - pd.Timedelta(minutes=5), offline=True, now_utc=now)
    active = svc.predict(last.started_at + pd.Timedelta(minutes=2), offline=True, now_utc=now)
    empty = pd.DataFrame({"region": [], "started_at": pd.to_datetime([], utc=True)})
    X = pd.DataFrame([extract_single_timestamp_features(quiet.moment_t_utc, alerts, empty)])
    Xa = pd.DataFrame([extract_single_timestamp_features(active.moment_t_utc, alerts, empty)])
    assert not quiet.kyiv_status.is_active and active.kyiv_status.is_active
    assert quiet.prob_calibrated == pytest.approx(onset.predict_proba(X)[0])
    assert quiet.prob_raw == pytest.approx(onset.predict_proba_raw(X)[0])
    assert quiet.prob_raw != pytest.approx(quiet.prob_calibrated, abs=1e-6)
    assert quiet.continuation_prob_1h is None
    assert active.continuation_prob_1h == pytest.approx(cont.predict_proba(Xa)[0])


def test_late_neighbor_data_does_not_age_the_served_models(tmp_path, synthetic_pipeline, monkeypatch):
    path, snap_ts, alerts, neighbors = tae.load_datasets()
    late = neighbors[neighbors["started_at"] < snap_ts - pd.Timedelta(days=20)]
    monkeypatch.setattr(tae, "load_datasets", lambda *a, **k: (path, snap_ts, alerts, late))
    meta = tae.run_training(reports_dir=tmp_path, quiet=True)
    assert pd.Timestamp(meta["served_trained_until"]) == snap_ts.floor("h")


def test_continuation_models_learn_from_val_and_are_scored_on_their_target(synthetic_pipeline, monkeypatch):
    seen = []
    fit = tae.ContinuationLogisticModel.fit
    monkeypatch.setattr(
        tae.ContinuationLogisticModel, "fit", lambda self, X, y: (seen.append(X.index.max()), fit(self, X, y))[1]
    )
    _, snap_ts, alerts, neighbors = tae.load_datasets()
    end = snap_ts.floor("h")
    df = tae.build_dataset(alerts, neighbors, end - pd.Timedelta(days=90), end, snap_ts)
    tae.fit_model_suite(*tae._xy(df[:-500]), *tae._xy(df[-500:]))
    assert seen and all(last == df.index[-1] for last in seen)


def test_backtest_pools_continuation_on_its_own_target(tmp_path, synthetic_pipeline, monkeypatch):
    frames = []
    real = tae.skill_table
    monkeypatch.setattr(tae, "skill_table", lambda f, *a, **k: (frames.append(f), real(f, *a, **k))[1])
    summary = tae.run_backtest(n_windows=2, window_days=14, reports_dir=tmp_path, quiet=True)
    cont = next(f for f in frames if "ContinuationLightGBM" in f)
    windows = [w["alert_continuation_1h"]["ContinuationLightGBM"] for w in summary["windows"]]
    expected = sum(w["positive_rate"] * w["n_samples"] for w in windows) / sum(w["n_samples"] for w in windows)
    assert cont["y"].mean() == pytest.approx(expected, abs=1e-3)
    assert 0 < cont["y"].mean() < 1  # on the onset target every active hour is 1


def test_bootstrap_resamples_whole_weeks_for_model_and_reference_together():
    """Model error is exactly half the reference error in every week, and weeks differ a lot."""
    idx = pd.date_range("2026-01-01", periods=24 * 7 * 6, freq="1h", tz="UTC")
    week = np.arange(len(idx)) // (24 * 7)
    y = pd.Series(0.0, index=idx)
    ref = pd.Series(0.1 * (week + 1), index=idx)
    res = pooled_skill(y, ref * np.sqrt(0.5), ref, rounds=500)
    assert res["ci95"] == pytest.approx([0.5, 0.5])  # paired: no noise from the reference

    good_week = pd.Series(np.where(week == 0, 0.0, 0.5), index=idx)
    res = pooled_skill(y, good_week, pd.Series(0.5, index=idx), rounds=2000)
    assert res["bss"] == pytest.approx(1 / 6, abs=1e-3)
    assert res["ci95"][0] == 0.0 and res["ci95"][1] >= 0.49  # 6 blocks, not 1008 "independent" hours


def test_duration_table_uses_active_hours_and_exact_bin_edges():
    idx = pd.date_range("2026-01-01", periods=300, freq="1h", tz="UTC")
    dur = np.tile([15.0, 16.0, 0.0], 100)
    X = pd.DataFrame({"kyiv_is_active_at_T": (dur > 0).astype(float), "kyiv_active_duration_min_at_T": dur}, index=idx)
    y = pd.Series(np.tile([1, 0, 0], 100), index=idx)  # the quiet rows would drag the first bin down
    table = DurationTableBaseline().fit(X, y)
    up_to_15, up_to_30 = table.predict_proba(X.iloc[:2])
    assert up_to_15 == pytest.approx((100 + 5) / 110) and up_to_30 == pytest.approx(5 / 110)


def test_train_explains_network_and_cache_problems(tmp_path, monkeypatch, capsys):
    from src.cli import main

    svc = _setup_fixture_workspace(tmp_path)

    def offline(**kwargs):
        raise requests.ConnectionError("no route")

    monkeypatch.setattr("src.cli.run_training", offline)
    assert main(["train"], service=svc) == 1
    assert "--offline" in capsys.readouterr().err
    svc.volunteer_path.unlink()
    assert main(["train", "--offline"], service=svc) == 1
    assert "кешу даних немає" in capsys.readouterr().err
