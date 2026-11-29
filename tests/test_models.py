"""Unit tests for baselines, calibrators, LightGBM wrappers, metrics, and dynamic splits."""

import numpy as np
import pandas as pd
import pytest

from src.data.grid import TRAIN_START, compute_dynamic_splits
from src.features.builder import FEATURE_COLUMNS
from src.models import (
    AlertContinuationModel,
    CalibratedLightGBM,
    ClimatologyBaseline,
    PersistenceBaseline,
    PlattCalibrator,
    RegimeAwareCalibrator,
)
from src.models.lgbm import NON_TREE_CONT_COLS
from src.train_and_evaluate import compute_metrics


def test_climatology_and_persistence_baselines():
    """Verify Climatology diurnal fallback and Persistence active/inactive bounds."""
    X = pd.DataFrame(
        {
            "hour_of_day_kyiv": [10, 10, 12, 12],
            "kyiv_is_active_at_T": [1.0, 0.0, 1.0, 0.0],
        }
    )
    y = pd.Series([1, 0, 1, 1])

    clim = ClimatologyBaseline().fit(X, y)
    # Hour 10 mean = 0.5, hour 12 mean = 1.0, unseen hour 3 -> global mean = 0.75
    preds_clim = clim.predict_proba(pd.DataFrame({"hour_of_day_kyiv": [10, 12, 3]}))
    assert preds_clim[0] == pytest.approx(0.5)
    assert preds_clim[1] == pytest.approx(1.0 - 1e-6)
    assert preds_clim[2] == pytest.approx(0.75)

    pers = PersistenceBaseline().fit(X, y)
    preds_pers = pers.predict_proba(pd.DataFrame({"kyiv_is_active_at_T": [1.0, 0.0]}))
    assert preds_pers[0] == pytest.approx(1.0 - 1e-6)
    assert preds_pers[1] == pytest.approx(0.5)


def test_platt_and_regime_calibrators():
    """Verify PlattCalibrator monotonicity and RegimeAwareCalibrator unfitted/prior behavior."""
    platt = PlattCalibrator(C=1.0).fit(
        np.array([0.1, 0.2, 0.8, 0.9]),
        np.array([0, 0, 1, 1]),
    )
    out = platt.predict(np.array([0.1, 0.9]))
    assert out[1] > out[0]

    rc = RegimeAwareCalibrator()
    with pytest.raises(ValueError, match="fitted"):
        rc.predict(np.array([0.2]), np.array([0.1]))

    raw_tr = np.linspace(0.05, 0.35, 30)
    prior_tr = np.linspace(0.05, 0.30, 30)
    y_val = (np.arange(20) % 3 == 0).astype(int)
    raw_va = np.linspace(0.05, 0.40, 20)
    prior_va = np.full(20, 0.33)
    brier, slope, shrink = rc.tune(raw_tr, prior_tr, raw_va, prior_va, y_val)
    assert 0.0 <= brier <= 1.0
    assert 0.5 <= slope <= 1.0
    assert 0.5 <= shrink <= 1.0

    # Higher raw probability at fixed prior must give higher calibrated probability
    p_low_high = rc.predict(np.array([0.1, 0.4]), np.array([0.2, 0.2]))
    assert p_low_high[1] > p_low_high[0]


def test_calibrated_lgbm_and_continuation_model_properties():
    """Verify unfitted errors, feature_importances_, and AlertContinuationModel behavior."""
    unfitted = CalibratedLightGBM()
    assert unfitted.feature_importances_.empty
    with pytest.raises(ValueError, match="fitted"):
        unfitted.predict_proba(pd.DataFrame({c: [0.0] for c in FEATURE_COLUMNS}))
    with pytest.raises(ValueError, match="fitted"):
        unfitted.predict_proba_raw(pd.DataFrame({c: [0.0] for c in FEATURE_COLUMNS}))

    cont_unfitted = AlertContinuationModel()
    with pytest.raises(ValueError, match="fitted"):
        cont_unfitted.predict_proba(pd.DataFrame({c: [0.0] for c in FEATURE_COLUMNS}))

    rng = np.random.default_rng(123)
    n = 90
    X = pd.DataFrame({c: rng.uniform(0.0, 1.0, size=n) for c in FEATURE_COLUMNS})
    X["kyiv_is_active_at_T"] = np.where(np.arange(n) % 2 == 0, 1.0, 0.0)
    y_cont = pd.Series((X["kyiv_active_duration_min_at_T"] > 0.45).astype(int))

    cont = AlertContinuationModel(refit_on_val=True)
    res = cont.fit_and_tune(
        X.iloc[:60],
        y_cont.iloc[:60],
        X.iloc[60:],
        y_cont.iloc[60:],
        param_candidates=[
            {
                "n_estimators": 8,
                "learning_rate": 0.1,
                "num_leaves": 4,
                "max_depth": 2,
                "min_child_samples": 3,
            }
        ],
    )
    assert res["refit_on_val"] is True
    for col in NON_TREE_CONT_COLS:
        assert col not in cont.feature_names_

    preds = cont.predict_proba(X.iloc[60:])
    assert len(preds) == 30
    assert np.all((preds >= 1e-6) & (preds <= 1.0 - 1e-6))

    # Also test feature_importances_ sorting on fitted CalibratedLightGBM
    lgbm = CalibratedLightGBM(use_calibration=False, refit_on_val=False)
    lgbm.fit_and_tune(
        X.iloc[:60],
        y_cont.iloc[:60],
        X.iloc[60:],
        y_cont.iloc[60:],
        param_candidates=[
            {
                "n_estimators": 8,
                "learning_rate": 0.1,
                "num_leaves": 4,
                "max_depth": 2,
                "min_child_samples": 3,
            }
        ],
    )
    fi = lgbm.feature_importances_
    assert list(fi.columns) == ["feature", "importance_split", "importance_gain"]
    assert fi["importance_gain"].is_monotonic_decreasing


def test_compute_metrics_and_dynamic_splits():
    """Verify compute_metrics edge cases and compute_dynamic_splits joint coverage clamp."""
    y_all_ones = np.array([1, 1, 1, 1])
    p_all = np.array([0.9, 0.8, 0.95, 0.7])
    m = compute_metrics(y_all_ones, p_all, climatology_brier=0.25, rolling_clim_brier=0.20)
    assert m["roc_auc"] == "N/A"
    assert m["pr_auc"] == "N/A"
    assert m["positive_rate"] == 1.0
    assert "bss_vs_rolling_clim" in m

    snap = pd.Timestamp("2026-11-29 21:30:00", tz="UTC")
    neigh_max = pd.Timestamp("2026-11-29 06:17:56", tz="UTC")
    tr_s, va_s, te_s, te_e = compute_dynamic_splits(snap, neighbor_max_ts=neigh_max)
    assert tr_s == TRAIN_START
    # (06:17:56 + 1h).floor("h") = 07:00:00 < 21:00:00
    assert te_e == pd.Timestamp("2026-11-29 07:00:00", tz="UTC")
    assert te_s == te_e - pd.Timedelta(days=28)
    assert va_s == te_s - pd.Timedelta(days=28)

    with pytest.raises(ValueError, match="Insufficient history"):
        compute_dynamic_splits(pd.Timestamp("2022-03-15 00:00:00", tz="UTC"))
