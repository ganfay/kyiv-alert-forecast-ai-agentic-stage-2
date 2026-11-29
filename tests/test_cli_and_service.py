"""Tests for AlertForecastService staleness guards and CLI UX commands."""

from datetime import datetime, timezone
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.cli import main as cli_main
from src.data.grid import compute_target, make_hourly_grid
from src.data.parser import parse_kyiv_digital_html, parse_volunteer_neighbor_starts
from src.features.builder import build_feature_matrix
from src.models import CalibratedLightGBM, ClimatologyBaseline, PersistenceBaseline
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
        "Київська область,2026-11-13 01:50:00+00:00,2026-11-13 02:50:00+00:00,False\n",
        encoding="utf-8",
    )

    alerts = parse_kyiv_digital_html(snap_path)
    neigh = parse_volunteer_neighbor_starts(volunteer_path)
    grid = make_hourly_grid(
        pd.Timestamp("2026-11-12 12:00:00", tz="UTC"),
        pd.Timestamp("2026-11-13 03:00:00", tz="UTC"),
    )
    X = build_feature_matrix(grid, alerts, neigh)
    y = compute_target(grid, alerts)

    clim = ClimatologyBaseline().fit(X, y)
    pers = PersistenceBaseline().fit(X, y)
    lgbm = CalibratedLightGBM(use_calibration=False)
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

    joblib.dump(clim, models_dir / "climatology_baseline.joblib")
    joblib.dump(pers, models_dir / "persistence_baseline.joblib")
    joblib.dump(lgbm, models_dir / "lightgbm_calibrated.joblib")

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

    # Querying within the snapshot's known horizon succeeds with exact ongoing duration
    res = svc.predict(
        timestamp="2026-11-13 03:10:00Z",
        offline=True,
        now_utc=nov29,
    )
    assert res.kyiv_status.is_active is True
    assert res.kyiv_status.active_duration_min == pytest.approx(10.0)


def test_future_and_missing_model_errors(tmp_path: Path):
    """Future timestamp and missing model artifact must raise typed ForecastErrors."""
    svc = _setup_fixture_workspace(tmp_path)
    now = datetime(2026, 11, 13, 3, 12, 0, tzinfo=timezone.utc)

    with pytest.raises(FutureTimestampError):
        svc.predict(timestamp="2026-11-13 05:00:00Z", offline=True, now_utc=now)

    (tmp_path / "models" / "lightgbm_calibrated.joblib").unlink()
    with pytest.raises(ModelNotReadyError):
        svc.predict(timestamp="2026-11-13 02:30:00Z", offline=True, now_utc=now)


def test_cli_status_history_and_predict_json(tmp_path: Path, capsys):
    """Verify CLI status, history, predict --json, and error formatting without touching repo data."""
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
    assert "forecast_probability_lgbm_calibrated" in payload

    rc = cli_main(
        ["-t", "2026-11-13 03:05:00Z", "--offline", "--json"],
        service=svc,
    )
    assert rc == 0
    payload_active = json.loads(capsys.readouterr().out)
    assert payload_active["kyiv_status_at_T"]["is_active"] is True

    # Stale offline run returns exit code 1 with friendly stderr message
    rc = cli_main(["--offline"], service=svc)
    assert rc == 1
    err = capsys.readouterr().err
    assert "Помилка:" in err
    assert "Підказка:" in err
