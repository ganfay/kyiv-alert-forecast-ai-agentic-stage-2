"""Tests for AlertForecastService staleness guards, P1 models, and CLI UX commands."""

from datetime import datetime, timezone
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.cli import main as cli_main
from src.data.grid import compute_continuation_target, compute_target, make_hourly_grid
from src.data.parser import parse_kyiv_digital_html, parse_volunteer_neighbor_starts
from src.features.builder import FEATURE_COLUMNS, build_feature_matrix
from src.models import (
    AlertContinuationModel,
    CalibratedLightGBM,
    ClimatologyBaseline,
    LogisticRegressionModel,
    PersistenceBaseline,
    RegimeAwareCalibrator,
    RollingClimatologyBaseline,
)
from src.models.registry import CONTINUATION_FILE, ONSET_FILE
from src.service import (
    AlertForecastService,
    DataStaleError,
    FutureTimestampError,
    ModelNotReadyError,
)


def _setup_fixture_workspace(tmp_path: Path):
    snapshots_dir = tmp_path / "snapshots"
    snapshots_dir.mkdir()
    volunteer_path = tmp_path / "volunteer.csv"
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    # Snapshot captured 2026-11-13 03:12:21Z with an ongoing alert started at 05:00 Kyiv (03:00Z)
    snap_path = snapshots_dir / "stats_20261113T031221Z.html"
    snap_path.write_text(
        """
        <table>
          <tr><td>05:00 13.11.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>
          <tr><td>03:00 13.11.26</td><td>🟢 Відбій тривоги</td><td>45\xa0хвилин</td></tr>
          <tr><td>02:15 13.11.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>
          <tr><td>18:00 12.11.26</td><td>🟢 Відбій тривоги</td><td>1\xa0годину</td></tr>
          <tr><td>17:00 12.11.26</td><td>🔴 Повітряна тривога!</td><td></td></tr>
        </table>
        """,
        encoding="utf-8",
    )

    volunteer_path.write_text(
        "region,started_at,finished_at,naive\n"
        "Сумська область,2026-11-12 15:00:00+00:00,2026-11-12 15:30:00+00:00,True\n"
        "Київська область,2026-11-13 01:50:00+00:00,2026-11-13 02:50:00+00:00,False\n"
        "Чернігівська область,2026-11-13 02:40:00+00:00,2026-11-13 03:20:00+00:00,False\n",
        encoding="utf-8",
    )

    alerts = parse_kyiv_digital_html(snap_path)
    neigh = parse_volunteer_neighbor_starts(volunteer_path)
    grid = make_hourly_grid(
        pd.Timestamp("2026-11-12 00:00:00", tz="UTC"),
        pd.Timestamp("2026-11-13 03:00:00", tz="UTC"),
    )
    X = build_feature_matrix(grid, alerts, neigh)
    y = compute_target(grid, alerts)
    y_cont = compute_continuation_target(grid, alerts)

    clim = ClimatologyBaseline().fit(X, y)
    rclim = RollingClimatologyBaseline().fit(X, y)
    pers = PersistenceBaseline().fit(X, y)
    lgbm = CalibratedLightGBM(use_calibration=False, refit_on_val=False)
    lgbm.fit_and_tune(
        X,
        y,
        X,
        y,
        param_candidates=[
            {
                "n_estimators": 5,
                "learning_rate": 0.1,
                "num_leaves": 4,
                "max_depth": 2,
                "min_child_samples": 1,
            }
        ],
    )
    cont_lgbm = AlertContinuationModel(use_calibration=False, refit_on_val=False)
    cont_lgbm.fit_and_tune(
        X,
        y_cont,
        X,
        y_cont,
        param_candidates=[
            {
                "n_estimators": 5,
                "learning_rate": 0.1,
                "num_leaves": 4,
                "max_depth": 2,
                "min_child_samples": 1,
            }
        ],
    )

    joblib.dump(clim, models_dir / "climatology_baseline.joblib")
    joblib.dump(rclim, models_dir / "rolling_climatology_baseline.joblib")
    joblib.dump(pers, models_dir / "persistence_baseline.joblib")
    joblib.dump(lgbm, models_dir / ONSET_FILE)
    joblib.dump(cont_lgbm, models_dir / CONTINUATION_FILE)

    svc = AlertForecastService(
        snapshots_dir=snapshots_dir,
        volunteer_path=volunteer_path,
        models_dir=models_dir,
        metrics_path=tmp_path / "metrics_test.json",
    )
    return svc


def test_offline_staleness_guard_prevents_eternal_ongoing_alert(tmp_path: Path):
    """Stale snapshot (2026-11-13) queried at 2026-11-29 in offline mode must fail cleanly."""
    svc = _setup_fixture_workspace(tmp_path)
    nov29 = datetime(2026, 11, 29, 20, 0, 0, tzinfo=timezone.utc)

    with pytest.raises(DataStaleError):
        svc.predict(timestamp=None, offline=True, now_utc=nov29)

    res = svc.predict(
        timestamp="2026-11-13 03:10:00Z",
        offline=True,
        now_utc=nov29,
    )
    assert res.kyiv_status.is_active is True
    assert res.kyiv_status.active_duration_min == pytest.approx(10.0)
    assert res.continuation_prob_1h is not None
    assert 0.0 < res.continuation_prob_1h < 1.0
    # Чернігівська область is active at 03:10Z (02:40 -> 03:20, naive=False)
    assert [n.region for n in res.neighbor_activity.active_neighbors_now] == ["Чернігівська область"]


def test_future_and_missing_model_errors(tmp_path: Path):
    """Future timestamp and missing model artifact must raise typed ForecastErrors."""
    svc = _setup_fixture_workspace(tmp_path)
    now = datetime(2026, 11, 13, 3, 12, 0, tzinfo=timezone.utc)

    with pytest.raises(FutureTimestampError):
        svc.predict(timestamp="2026-11-13 05:00:00Z", offline=True, now_utc=now)

    (tmp_path / "models" / ONSET_FILE).unlink()
    with pytest.raises(ModelNotReadyError):
        svc.predict(timestamp="2026-11-13 02:30:00Z", offline=True, now_utc=now)


def test_cli_status_history_and_predict_json(tmp_path: Path, capsys):
    """Verify CLI status, history, predict --json, continuation UX, and error formatting."""
    empty_svc = AlertForecastService(
        snapshots_dir=tmp_path / "empty_snaps",
        volunteer_path=tmp_path / "missing.csv",
        models_dir=tmp_path / "empty_models",
        metrics_path=tmp_path / "missing_metrics.json",
    )
    rc = cli_main(["status", "--no-color"], service=empty_svc)
    assert rc == 0
    out = capsys.readouterr().out
    assert "ВІДСУТНІЙ" in out
    assert "НЕ НАВЧЕНІ" in out

    svc = _setup_fixture_workspace(tmp_path)

    rc = cli_main(["history", "-n", "2", "--offline", "--no-color"], service=svc)
    assert rc == 0
    hist_out = capsys.readouterr().out
    assert "ТРИВАЄ ЗАРАЗ" in hist_out

    rc = cli_main(
        ["-t", "2026-11-13 02:30:00Z", "--offline", "--json"],
        service=svc,
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kyiv_status_at_T"]["is_active"] is False
    assert payload["neighbor_activity"]["starts_last_1h"] == 1
    assert "baseline_rolling_climatology" in payload
    assert payload["continuation_at_T_plus_1h"] is None

    rc = cli_main(
        ["-t", "2026-11-13 03:05:00Z", "--offline", "--json"],
        service=svc,
    )
    assert rc == 0
    payload_active = json.loads(capsys.readouterr().out)
    assert payload_active["kyiv_status_at_T"]["is_active"] is True
    assert payload_active["continuation_at_T_plus_1h"] is not None
    assert len(payload_active["neighbor_activity"]["active_now"]) == 1

    # Human terminal view during active alert displays continuation forecast
    rc = cli_main(["-t", "2026-11-13 03:05:00Z", "--offline", "--no-color"], service=svc)
    assert rc == 0
    active_txt = capsys.readouterr().out
    assert "Ще триватиме о" in active_txt
    assert "Активні зараз (підтверджені)" in active_txt

    # Stale offline run returns exit code 1 with friendly stderr message
    rc = cli_main(["--offline"], service=svc)
    assert rc == 1
    err = capsys.readouterr().err
    assert "Помилка:" in err
    assert "Підказка:" in err


def test_p1_pure_onset_separation_and_regime_calibration():
    """Onset models must exclude non-tree columns, return 1.0 when active, and adapt to 14d prior."""
    rng = np.random.default_rng(7)
    n = 120
    X = pd.DataFrame({c: rng.uniform(0.0, 1.0, size=n) for c in FEATURE_COLUMNS})
    X["kyiv_is_active_at_T"] = np.where(np.arange(n) % 4 == 0, 1.0, 0.0)
    X["kyiv_onset_rate_14d"] = np.linspace(0.05, 0.35, n)
    y = pd.Series(
        np.where(
            X["kyiv_is_active_at_T"] == 1.0,
            1,
            (X["neighbor_starts_last_1h"] + 0.3 * X["kyiv_onset_rate_14d"] > 0.55).astype(int),
        ),
        index=X.index,
    )

    X_tr, y_tr = X.iloc[:80], y.iloc[:80]
    X_va, y_va = X.iloc[80:], y.iloc[80:]

    lgbm = CalibratedLightGBM(refit_on_val=True)
    lgbm.fit_and_tune(
        X_tr,
        y_tr,
        X_va,
        y_va,
        param_candidates=[
            {"n_estimators": 10, "learning_rate": 0.1, "num_leaves": 4, "max_depth": 2, "min_child_samples": 5}
        ],
    )
    assert "kyiv_is_active_at_T" not in lgbm.feature_names_
    assert "kyiv_active_duration_min_at_T" not in lgbm.feature_names_
    assert "kyiv_onset_rate_14d" not in lgbm.feature_names_
    assert isinstance(lgbm.calibrator_, RegimeAwareCalibrator)

    lr = LogisticRegressionModel().fit_and_calibrate(X_tr, y_tr, X_va, y_va)
    rclim = RollingClimatologyBaseline().fit(X_tr, y_tr)

    probs_lgbm = lgbm.predict_proba(X_va)
    probs_lr = lr.predict_proba(X_va)
    probs_rclim = rclim.predict_proba(X_va)
    act_va = (X_va["kyiv_is_active_at_T"] == 1.0).to_numpy()
    assert np.all(probs_lgbm[act_va] >= 1.0 - 1e-6)
    assert np.all(probs_lr[act_va] >= 1.0 - 1e-6)
    assert np.all(probs_rclim[act_va] >= 1.0 - 1e-6)

    # Identical feature row under quiet (0.05) vs elevated (0.40) 14d onset rate must shift calibrated prob up
    probe = X_va.iloc[[1, 1]].copy()
    probe["kyiv_is_active_at_T"] = 0.0
    probe.iloc[0, probe.columns.get_loc("kyiv_onset_rate_14d")] = 0.05
    probe.iloc[1, probe.columns.get_loc("kyiv_onset_rate_14d")] = 0.40
    p_probe = lgbm.predict_proba(probe)
    assert p_probe[1] > p_probe[0]


def test_reset_cache_and_cli_reset(tmp_path: Path, capsys):
    """reset_cache() and CLI `reset` must delete snapshots, volunteer CSV, and model artifacts."""
    ws1 = tmp_path / "ws_service"
    ws1.mkdir()
    svc1 = _setup_fixture_workspace(ws1)
    (svc1.models_dir / "metadata.json").write_text("{}", encoding="utf-8")

    st_before = svc1.status(now_utc=datetime(2026, 11, 13, 3, 20, tzinfo=timezone.utc))
    assert st_before.snapshot_exists is True
    assert st_before.volunteer_exists is True
    assert st_before.models_ready is True

    counts = svc1.reset_cache()
    assert counts == {"snapshots_removed": 1, "volunteer_removed": 1, "models_removed": 6}
    assert list(svc1.snapshots_dir.glob("stats_*.html")) == []
    assert not svc1.volunteer_path.exists()
    assert list(svc1.models_dir.glob("*.joblib")) == []
    assert not (svc1.models_dir / "metadata.json").exists()

    ws2 = tmp_path / "ws_cli"
    ws2.mkdir()
    svc2 = _setup_fixture_workspace(ws2)
    (svc2.models_dir / "metadata.json").write_text("{}", encoding="utf-8")

    rc = cli_main(["reset", "--no-color"], service=svc2)
    assert rc == 0
    out = capsys.readouterr().out
    assert "Кеш очищено" in out

    rc = cli_main(["status", "--json"], service=svc2)
    assert rc == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["snapshot_exists"] is False
    assert status_payload["volunteer_exists"] is False
    assert status_payload["models_ready"] is False


def test_cli_cold_start_auto_bootstrap(tmp_path: Path, monkeypatch, capsys):
    """When models are missing and not --offline, CLI predict auto-bootstraps before forecasting."""
    svc = AlertForecastService(
        snapshots_dir=tmp_path / "snapshots",
        volunteer_path=tmp_path / "volunteer.csv",
        models_dir=tmp_path / "models",
        metrics_path=tmp_path / "metrics_test.json",
    )
    called: dict = {}

    def fake_run_training(**kwargs):
        called.update(kwargs)
        bootstrapped = _setup_fixture_workspace(tmp_path)
        assert bootstrapped.models_dir == svc.models_dir
        return {}

    monkeypatch.setattr("src.cli.run_training", fake_run_training)

    rc = cli_main(["-t", "2026-11-13 03:05:00Z", "--json"], service=svc)
    assert rc == 0
    captured = capsys.readouterr()
    assert "Перший запуск з нуля" in captured.err
    assert called["quiet"] is True
    assert callable(called["progress_callback"])
    payload = json.loads(captured.out)
    assert payload["kyiv_status_at_T"]["is_active"] is True


def test_cli_and_service_timezone_flag_invariance_and_display(tmp_path: Path, capsys):
    """Same physical UTC instant in Kyiv/Warsaw/UTC must yield identical model probabilities."""
    svc = _setup_fixture_workspace(tmp_path)
    ref_now = datetime(2026, 11, 13, 3, 12, tzinfo=timezone.utc)

    res_kyiv = svc.predict(
        timestamp="2026-11-13 05:05:00",
        offline=True,
        now_utc=ref_now,
        tz="Europe/Kyiv",
    )
    res_waw = svc.predict(
        timestamp="2026-11-13 04:05:00",
        offline=True,
        now_utc=ref_now,
        tz="Europe/Warsaw",
    )
    res_utc = svc.predict(
        timestamp="2026-11-13 03:05:00",
        offline=True,
        now_utc=ref_now,
        tz="UTC",
    )

    assert res_kyiv.moment_t_utc == res_waw.moment_t_utc == res_utc.moment_t_utc
    assert res_waw.prob_calibrated == pytest.approx(res_kyiv.prob_calibrated)
    assert res_utc.prob_calibrated == pytest.approx(res_kyiv.prob_calibrated)
    assert res_waw.prob_raw == pytest.approx(res_kyiv.prob_raw)
    assert res_utc.prob_raw == pytest.approx(res_kyiv.prob_raw)
    assert res_waw.continuation_prob_1h == pytest.approx(res_kyiv.continuation_prob_1h)
    assert res_utc.continuation_prob_1h == pytest.approx(res_kyiv.continuation_prob_1h)

    rc = cli_main(
        ["--tz", "Europe/Warsaw", "-t", "2026-11-13 04:05:00", "--offline", "--no-color"],
        service=svc,
    )
    assert rc == 0
    waw_out = capsys.readouterr().out
    assert "Вікно (Europe/Warsaw):" in waw_out
    assert "04:05 -> 05:05 CET" in waw_out
    assert "Ще триватиме о 05:05" in waw_out

    rc = cli_main(["--tz", "UTC", "status", "--json"], service=svc)
    assert rc == 0
    st_json = json.loads(capsys.readouterr().out)
    assert st_json["display_timezone"] == "UTC"
    assert st_json["kyiv_latest_event_display"].endswith("UTC")

    rc = cli_main(["history", "--tz", "UTC", "--offline", "--no-color"], service=svc)
    assert rc == 0
    hist_out = capsys.readouterr().out
    assert "Часова зона:        UTC" in hist_out
    assert "2026-11-13 03:00" in hist_out

    rc = cli_main(["--tz", "Mars/Phobos", "--offline"], service=svc)
    assert rc == 1
    err = capsys.readouterr().err
    assert "Помилка:" in err
    assert "Невідома часова зона" in err
