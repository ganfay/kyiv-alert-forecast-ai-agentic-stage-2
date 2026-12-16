"""Train and evaluate models on chronological splits with strict leakage defense.

Evaluates models on the Test split (last 28 days by default: 2026-09-14 to 2026-10-12):
- [T, T+1h) Alert Intersection (Overall + Subset A: New Alert Onset when inactive at T):
  1. Climatology Baseline (historical hourly rate)
  2. Rolling Climatology Baseline (causal trailing 14-day onset rate)
  3. Persistence Baseline
  4. Logistic Regression (pure-onset + log1p + regime calibration)
  5. Calibrated LightGBM (pure-onset + post-calibration tuning + Train+Val refit)

- Subset B: Alert Continuation at T+1h (P(active at T+1h | active at T)):
  1. Continuation Climatology
  2. Continuation Rolling 14d
  3. Continuation Logistic Regression
  4. Continuation LightGBM (AlertContinuationModel)

Kyiv-only twins of the LightGBM models (no volunteer neighbor features) are trained too:
the service switches to them when the neighbor dataset lags behind T.

After evaluation the served models are refit on all available data (production refit),
so live forecasts are never frozen on the evaluation split.
"""

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Ensure repository root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.data.fetcher import (
    DEFAULT_SNAPSHOTS_DIR,
    DEFAULT_VOLUNTEER_CSV,
    ProgressCallback,
    parse_snapshot_timestamp,
    sync_datasets,
)
from src.data.grid import (
    TEST_END,
    TEST_START,
    TRAIN_START,
    VAL_START,
    compute_continuation_target,
    compute_dynamic_splits,
    compute_target,
    make_hourly_grid,
    split_time_series,
)
from src.data.parser import parse_kyiv_digital_html, parse_volunteer_neighbor_starts
from src.features.builder import NEIGHBOR_FEATURE_COLUMNS, build_feature_matrix
from src.models import (
    AlertContinuationModel,
    CalibratedLightGBM,
    ClimatologyBaseline,
    ContinuationLogisticModel,
    DurationTableBaseline,
    LogisticRegressionModel,
    PersistenceBaseline,
    RollingClimatologyBaseline,
)
from src.models.registry import (
    CONTINUATION_MODEL,
    MODEL_SCHEMA,
    ONSET_MODEL,
    SERVED_MODEL_FILES,
    library_versions,
)
from src.skill import skill_table

logger = logging.getLogger(__name__)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    climatology_brier: Optional[float] = None,
    rolling_clim_brier: Optional[float] = None,
) -> dict:
    """Compute standard classification and calibration metrics."""
    brier = float(brier_score_loss(y_true, y_prob, pos_label=1))
    bss = (
        float(1.0 - (brier / climatology_brier))
        if (climatology_brier and climatology_brier > 0)
        else 0.0
    )

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))

    if n_pos > 0 and n_neg > 0:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    ll = float(log_loss(y_true, np.clip(y_prob, 1e-6, 1.0 - 1e-6), labels=[0, 1]))

    out = {
        "brier_score": round(brier, 5),
        "brier_skill_score": round(bss, 4),
        "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else "N/A",
        "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else "N/A",
        "log_loss": round(ll, 4),
        "n_samples": len(y_true),
        "positive_rate": round(float(np.mean(y_true)), 4),
    }
    if rolling_clim_brier is not None and rolling_clim_brier > 0:
        out["bss_vs_rolling_clim"] = round(float(1.0 - (brier / rolling_clim_brier)), 4)
    return out


def _resolve_split_boundaries(
    snapshot_ts: pd.Timestamp,
    neighbor_max_ts: Optional[pd.Timestamp] = None,
    latest: bool = False,
    split_end: Optional[str] = None,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    snap_floor = snapshot_ts.floor("h")
    if split_end:
        parsed_end = pd.Timestamp(split_end)
        if parsed_end.tz is None:
            parsed_end = parsed_end.tz_localize("UTC")
        else:
            parsed_end = parsed_end.tz_convert("UTC")
        test_end = min(parsed_end.floor("h"), snap_floor)
        test_start = test_end - pd.Timedelta(days=28)
        val_start = test_start - pd.Timedelta(days=28)
        return TRAIN_START, val_start, test_start, test_end

    if latest or snap_floor < TEST_END:
        return compute_dynamic_splits(snapshot_ts, neighbor_max_ts=neighbor_max_ts)

    return TRAIN_START, VAL_START, TEST_START, TEST_END


LATEST_WINDOWS = 4

ONSET_MODEL_NAMES = (
    "Climatology",
    "RollingClimatology",
    "Persistence",
    "LogisticRegression",
    "LogisticRegression_KyivOnly",
    "LightGBM",
    "LightGBM_KyivOnly",
)


def _stage(msg: str) -> None:
    """Write a clean training stage progress line to stderr."""
    print(msg, file=sys.stderr, flush=True)


def load_datasets(
    refresh: bool = False,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    volunteer_path: Path = DEFAULT_VOLUNTEER_CSV,
    progress_callback: Optional[ProgressCallback] = None,
    max_age_seconds: Optional[float] = None,
) -> Tuple[Path, pd.Timestamp, pd.DataFrame, pd.DataFrame]:
    """Sync and parse both datasets; returns (snapshot_path, snapshot_ts, kyiv_alerts, neighbor_starts)."""
    snapshot, neighbor_csv = sync_datasets(
        snapshots_dir=snapshots_dir,
        volunteer_path=volunteer_path,
        force_fetch=refresh,
        kyiv_max_age_seconds=max_age_seconds,
        volunteer_max_age_seconds=max_age_seconds,
        progress_callback=progress_callback,
    )
    snap_ts = pd.Timestamp(parse_snapshot_timestamp(snapshot))
    alerts_df = parse_kyiv_digital_html(snapshot)
    neighbor_df = parse_volunteer_neighbor_starts(neighbor_csv)
    if alerts_df.empty:
        raise RuntimeError(f"Parsed 0 Kyiv alerts from snapshot {snapshot}.")
    if neighbor_df.empty:
        raise RuntimeError(f"Parsed 0 neighbor alert starts from {neighbor_csv}.")
    return snapshot, snap_ts, alerts_df, neighbor_df


def build_dataset(
    alerts_df: pd.DataFrame,
    neighbor_df: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    snap_ts: pd.Timestamp,
) -> pd.DataFrame:
    """Hourly causal feature matrix over [start, end) with ``target`` and ``target_cont`` columns."""
    grid = make_hourly_grid(start, end)
    df_all = build_feature_matrix(grid, alerts_df, neighbor_df)
    df_all["target"] = compute_target(grid, alerts_df, snapshot_time_utc=snap_ts)
    df_all["target_cont"] = compute_continuation_target(grid, alerts_df, snapshot_time_utc=snap_ts)
    return df_all


def _xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    return df.drop(columns=["target", "target_cont"]), df["target"], df["target_cont"]


def rolling_continuation_rate(df_all: pd.DataFrame, fallback: float) -> pd.Series:
    """Causal rolling 14d continuation rate from completed active hours [T-336h, T-1h]."""
    act = (df_all["kyiv_is_active_at_T"] == 1).astype(float)
    hit = ((df_all["kyiv_is_active_at_T"] == 1) & (df_all["target_cont"] == 1)).astype(float)
    return (
        (
            hit.shift(1).rolling(336, min_periods=12).sum()
            / act.shift(1).rolling(336, min_periods=12).sum().replace(0, np.nan)
        )
        .fillna(fallback)
        .clip(0.05, 0.95)
    )


def fit_model_suite(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    yc_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    yc_val: pd.Series,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fit every onset and continuation model on Train (tuning on Val, refit on Train + Val)."""
    models: Dict[str, Any] = {}
    tuning: Dict[str, Any] = {}

    models["Climatology"] = ClimatologyBaseline().fit(X_train, y_train)
    models["RollingClimatology"] = RollingClimatologyBaseline().fit(X_train, y_train)
    models["Persistence"] = PersistenceBaseline().fit(X_train, y_train)
    models["LogisticRegression"] = LogisticRegressionModel().fit_and_calibrate(X_train, y_train, X_val, y_val)

    models["LogisticRegression_KyivOnly"] = LogisticRegressionModel(
        exclude_cols=NEIGHBOR_FEATURE_COLUMNS
    ).fit_and_calibrate(X_train, y_train, X_val, y_val)

    for name, excl in (("LightGBM", None), ("LightGBM_KyivOnly", NEIGHBOR_FEATURE_COLUMNS)):
        m = CalibratedLightGBM(exclude_cols=excl)
        tuning[f"onset_{name}"] = m.fit_and_tune(X_train, y_train, X_val, y_val)
        models[name] = m

    for name, excl in (
        ("ContinuationLightGBM", None),
        ("ContinuationLightGBM_KyivOnly", NEIGHBOR_FEATURE_COLUMNS),
    ):
        m = AlertContinuationModel(exclude_cols=excl)
        tuning[f"cont_{name}"] = m.fit_and_tune(X_train, yc_train, X_val, yc_val)
        models[name] = m

    X_trva = pd.concat([X_train, X_val])
    yc_trva = pd.concat([yc_train, yc_val])
    models["ContinuationLogistic"] = ContinuationLogisticModel().fit(X_trva, yc_trva)

    models["ContinuationLogistic_KyivOnly"] = ContinuationLogisticModel(
        exclude_cols=NEIGHBOR_FEATURE_COLUMNS
    ).fit(X_trva, yc_trva)
    models["ContinuationDurationTable"] = DurationTableBaseline().fit(X_trva, yc_trva)

    act_tr = (X_train["kyiv_is_active_at_T"] == 1).to_numpy()
    models["cont_clim_rate"] = float(yc_train.loc[act_tr].mean()) if act_tr.any() else 0.5
    return models, tuning


def evaluate_suite(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    yc_test: pd.Series,
    roll_cont_test: pd.Series,
) -> Dict[str, Any]:
    """Score every model on Test: overall, Subset A (onset) and Subset B (continuation)."""
    test_preds = {name: models[name].predict_proba(X_test) for name in ONSET_MODEL_NAMES}
    mask_inactive = (X_test["kyiv_is_active_at_T"] == 0).to_numpy()
    mask_active = ~mask_inactive
    y_arr = y_test.to_numpy()

    clim_b = brier_score_loss(y_arr, test_preds["Climatology"], pos_label=1)
    rclim_b = brier_score_loss(y_arr, test_preds["RollingClimatology"], pos_label=1)
    clim_ib = brier_score_loss(y_arr[mask_inactive], test_preds["Climatology"][mask_inactive], pos_label=1)
    rclim_ib = brier_score_loss(
        y_arr[mask_inactive], test_preds["RollingClimatology"][mask_inactive], pos_label=1
    )

    overall, onset = {}, {}
    for name, p in test_preds.items():
        overall[name] = compute_metrics(y_arr, p, climatology_brier=clim_b, rolling_clim_brier=rclim_b)
        onset[name] = compute_metrics(
            y_arr[mask_inactive], p[mask_inactive], climatology_brier=clim_ib, rolling_clim_brier=rclim_ib
        )

    continuation: Dict[str, Any] = {}
    cont_preds: Dict[str, np.ndarray] = {}
    if mask_active.sum() > 0:
        X_act = X_test.loc[mask_active]
        y_c = yc_test.loc[mask_active].to_numpy()
        cont_preds = {
            "ContinuationClimatology": np.full(len(X_act), models["cont_clim_rate"], dtype=float),
            "ContinuationRolling14d": roll_cont_test.loc[X_act.index].to_numpy(),
            "ContinuationDurationTable": models["ContinuationDurationTable"].predict_proba(X_act),
            "ContinuationLogistic": models["ContinuationLogistic"].predict_proba(X_act),
            "ContinuationLogistic_KyivOnly": models["ContinuationLogistic_KyivOnly"].predict_proba(X_act),
            "ContinuationLightGBM": models["ContinuationLightGBM"].predict_proba(X_act),
            "ContinuationLightGBM_KyivOnly": models["ContinuationLightGBM_KyivOnly"].predict_proba(X_act),
        }
        cc_b = brier_score_loss(y_c, cont_preds["ContinuationClimatology"], pos_label=1)
        cr_b = brier_score_loss(y_c, cont_preds["ContinuationRolling14d"], pos_label=1)
        continuation = {
            name: compute_metrics(y_c, p, climatology_brier=cc_b, rolling_clim_brier=cr_b)
            for name, p in cont_preds.items()
        }

    return {
        "overall": overall,
        "new_alert_onset": onset,
        "alert_continuation_1h": continuation,
        "test_preds": test_preds,
        "cont_preds": cont_preds,
        "mask_inactive": mask_inactive,
    }


def save_models(models: Dict[str, Any], models_dir: Path) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    for name, fname in SERVED_MODEL_FILES.items():
        joblib.dump(models[name], models_dir / fname)


def _save_figures(
    figures_dir: Path,
    y_test: pd.Series,
    test_preds: Dict[str, np.ndarray],
    mask_inactive: np.ndarray,
    lgbm: CalibratedLightGBM,
    test_end: pd.Timestamp,
) -> Tuple[Path, Path, Path, Path]:
    """Render ROC/PR, calibration, feature importance and timeline figures."""
    logger.info("Generating figures in %s...", figures_dir)
    plt.style.use(
        "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    )

    colors = {
        "Climatology": "gray",
        "RollingClimatology": "#8c564b",
        "Persistence": "orange",
        ONSET_MODEL: "blue",
        "LightGBM": "green",
    }

    # Figure 1: ROC & PR Curves on Subset A (New Alert Onset — the non-trivial ML task)
    y_te_inact = y_test.values[mask_inactive]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for name in ("Climatology", "RollingClimatology", ONSET_MODEL, "LightGBM"):
        p_sub = test_preds[name][mask_inactive]
        fpr, tpr, _ = roc_curve(y_te_inact, p_sub)
        auc_val = roc_auc_score(y_te_inact, p_sub)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", color=colors[name], lw=2)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curve — Subset A: New Alert Onset (28 Days)", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate", fontsize=11)
    axes[0].set_ylabel("True Positive Rate", fontsize=11)
    axes[0].legend(loc="lower right")

    for name in ("Climatology", "RollingClimatology", ONSET_MODEL, "LightGBM"):
        p_sub = test_preds[name][mask_inactive]
        prec, rec, _ = precision_recall_curve(y_te_inact, p_sub)
        pr_val = average_precision_score(y_te_inact, p_sub)
        axes[1].plot(rec, prec, label=f"{name} (PR-AUC = {pr_val:.3f})", color=colors[name], lw=2)
    axes[1].axhline(
        y_te_inact.mean(),
        color="k",
        linestyle="--",
        alpha=0.5,
        label=f"Base Rate ({y_te_inact.mean():.2f})",
    )
    axes[1].set_title("Precision-Recall — Subset A: New Alert Onset", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Recall", fontsize=11)
    axes[1].set_ylabel("Precision", fontsize=11)
    axes[1].legend(loc="upper right")
    plt.tight_layout()
    fig1_path = figures_dir / "roc_pr_curves.png"
    plt.savefig(fig1_path, dpi=200)
    plt.close()

    # Figure 2: Calibration Curves (Overall + Subset A)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for name in ("Climatology", "RollingClimatology", ONSET_MODEL, "LightGBM"):
        prob_true, prob_pred = calibration_curve(y_test, test_preds[name], n_bins=8, strategy="uniform")
        axes[0].plot(prob_pred, prob_true, marker="o", label=name, color=colors[name], lw=2)
    axes[0].plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated", alpha=0.7)
    axes[0].set_title("Calibration Curve — Overall Test Split", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("Mean Predicted Probability", fontsize=11)
    axes[0].set_ylabel("Fraction of Positives", fontsize=11)
    axes[0].legend(loc="upper left")

    for name in ("Climatology", "RollingClimatology", ONSET_MODEL, "LightGBM"):
        prob_true, prob_pred = calibration_curve(
            y_te_inact, test_preds[name][mask_inactive], n_bins=8, strategy="uniform"
        )
        axes[1].plot(prob_pred, prob_true, marker="o", label=name, color=colors[name], lw=2)
    axes[1].plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated", alpha=0.7)
    axes[1].set_title("Calibration Curve — Subset A: New Alert Onset", fontsize=12.5, fontweight="bold")
    axes[1].set_xlabel("Mean Predicted Probability", fontsize=11)
    axes[1].set_ylabel("Fraction of Positives", fontsize=11)
    axes[1].legend(loc="upper left")
    plt.tight_layout()
    fig2_path = figures_dir / "calibration_curve.png"
    plt.savefig(fig2_path, dpi=200)
    plt.close()

    # Figure 3: Feature Importance (Gain)
    fi_df = lgbm.feature_importances_
    top_fi = fi_df.head(15).sort_values("importance_gain", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(top_fi["feature"], top_fi["importance_gain"], color="#2b5c8f")
    ax.set_title("Pure-Onset LightGBM Feature Importance (Gain)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Total Gain", fontsize=11)
    plt.tight_layout()
    fig3_path = figures_dir / "feature_importance.png"
    plt.savefig(fig3_path, dpi=200)
    plt.close()

    # Figure 4: Timeline (Last 7 Days of Test: Actual vs Forecast)
    last_7d_start = test_end - pd.Timedelta(days=7)
    t_mask = (y_test.index >= last_7d_start) & (y_test.index < test_end)

    t_idx = y_test.index[t_mask]
    y_sub = y_test[t_mask]
    p_served_sub = test_preds[ONSET_MODEL][t_mask]
    p_rclim_sub = test_preds["RollingClimatology"][t_mask]

    fig, ax = plt.subplots(figsize=(15, 6))
    ax.fill_between(
        t_idx,
        0,
        y_sub.values,
        color="red",
        alpha=0.25,
        step="post",
        label="Actual Alert Active in [T, T+1h)",
    )
    ax.plot(t_idx, p_served_sub, label=f"{ONSET_MODEL} (served)", color="blue", lw=2)
    ax.plot(t_idx, p_rclim_sub, label="Rolling Climatology (14d)", color="#8c564b", lw=1.5, linestyle="--")

    ax.set_title(
        f"Forecast Timeline vs Ground Truth (Last 7 Days: "
        f"{last_7d_start.strftime('%b %d')} to {test_end.strftime('%b %d, %Y')})",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Time (UTC)", fontsize=11)
    ax.set_ylabel("Probability / Active State", fontsize=11)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig4_path = figures_dir / "timeline_actual_vs_pred.png"
    plt.savefig(fig4_path, dpi=200)
    plt.close()
    return fig1_path, fig2_path, fig3_path, fig4_path


def _print_table(title: str, results: Dict[str, Any], cols: List[str]) -> None:
    print(title)
    print(pd.DataFrame(results).T[cols].to_string())


def run_training(
    refresh: bool = False,
    latest: bool = False,
    split_end: Optional[str] = None,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    volunteer_path: Path = DEFAULT_VOLUNTEER_CSV,
    reports_dir: Path = PROJECT_ROOT / "reports",
    progress_callback: Optional[ProgressCallback] = None,
    quiet: bool = False,
    production_refit: bool = True,
    max_age_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate all models on a chronological Test split, then refit served models on all data.

    With ``production_refit=False`` the evaluation models themselves are served.
    """
    figures_dir = Path(reports_dir) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path(reports_dir) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(reports_dir) / "metrics_test.json"
    n_steps = 5 if production_refit else 4

    # 1. Ingest & Sync Data
    t_stage = time.perf_counter()
    _stage(f"⏳ [1/{n_steps}] Завантаження та синхронізація датасетів...")
    snapshot, snap_ts, alerts_df, neighbor_df = load_datasets(
        refresh, snapshots_dir, volunteer_path, progress_callback, max_age_seconds=max_age_seconds
    )
    logger.info(
        "Parsed %d Kyiv alerts (snapshot %s) and %d neighbor starts.",
        len(alerts_df),
        snap_ts.isoformat(),
        len(neighbor_df),
    )
    _stage(
        f"✓ [1/{n_steps}] Дані готові: {len(alerts_df)} тривог Києва, "
        f"{len(neighbor_df)} стартів сусідів ({time.perf_counter() - t_stage:.1f}s)"
    )

    # 2. Grid, targets, causal features
    t_stage = time.perf_counter()
    neighbor_max_ts = neighbor_df["started_at"].max()
    train_start, val_start, test_start, test_end = _resolve_split_boundaries(
        snap_ts, neighbor_max_ts=neighbor_max_ts, latest=latest, split_end=split_end
    )
    _stage(f"⏳ [2/{n_steps}] Побудова каузальних фіч для {len(make_hourly_grid(train_start, test_end))} годин...")
    df_all = build_dataset(alerts_df, neighbor_df, train_start, test_end, snap_ts)
    train_df, val_df, test_df = split_time_series(
        df_all, train_start=train_start, val_start=val_start, test_start=test_start, test_end=test_end
    )
    X_train, y_train, yc_train = _xy(train_df)
    X_val, y_val, yc_val = _xy(val_df)
    X_test, y_test, yc_test = _xy(test_df)
    logger.info(
        "Train: %d hours (pos: %.1f%%) | Val: %d hours (pos: %.1f%%) | Test: %d hours (pos: %.1f%%)",
        len(X_train), y_train.mean() * 100, len(X_val), y_val.mean() * 100, len(X_test), y_test.mean() * 100,
    )
    _stage(
        f"✓ [2/{n_steps}] Матрицю фіч побудовано ({X_train.shape[1]} фіч, "
        f"{time.perf_counter() - t_stage:.1f}s)"
    )

    # 3. Fit evaluation models
    t_stage = time.perf_counter()
    _stage(f"⏳ [3/{n_steps}] Навчання та калібрування моделей (Baselines, Logistic, LightGBM + Continuation)...")
    eval_models, tuning = fit_model_suite(X_train, y_train, yc_train, X_val, y_val, yc_val)
    _stage(f"✓ [3/{n_steps}] Моделі навчено ({time.perf_counter() - t_stage:.1f}s)")

    # 4. Evaluate on Test
    t_stage = time.perf_counter()
    _stage(f"⏳ [4/{n_steps}] Оцінка на Test ({len(X_test)} год) та побудова графіків...")
    roll_cont = rolling_continuation_rate(df_all, eval_models["cont_clim_rate"])
    ev = evaluate_suite(eval_models, X_test, y_test, yc_test, roll_cont)
    results_overall = ev["overall"]
    results_inactive = ev["new_alert_onset"]
    results_continuation = ev["alert_continuation_1h"]
    mask_inactive = ev["mask_inactive"]

    if not quiet:
        cols = ["brier_score", "brier_skill_score", "bss_vs_rolling_clim", "roc_auc", "pr_auc", "log_loss"]
        print("\n" + "=" * 102)
        print(
            f"TEST EVALUATION REPORT ({test_start.strftime('%Y-%m-%d %H:%M')} to "
            f"{test_end.strftime('%Y-%m-%d %H:%M')} UTC, {len(X_test)} HOURS)"
        )
        print("=" * 102)
        _print_table(
            f"\n--- 1. OVERALL [T, T+1h) (ALL {len(X_test)} HOURS; active hours are trivially 1.0) ---",
            results_overall,
            cols,
        )
        _print_table(
            f"\n--- 2. SUBSET A: NEW ALERT ONSET (kyiv_is_active_at_T == 0) [N = {mask_inactive.sum()} hours] ---",
            results_inactive,
            cols + ["positive_rate"],
        )
        if results_continuation:
            _print_table(
                f"\n--- 3. SUBSET B: ALERT CONTINUATION AT T+1h [N = {(~mask_inactive).sum()} hours] ---",
                results_continuation,
                cols + ["positive_rate"],
            )

    metrics_summary = {
        "test_window_utc": [test_start.isoformat(), test_end.isoformat()],
        "overall": results_overall,
        "new_alert_onset": results_inactive,
        "alert_continuation_1h": results_continuation,
        "tuning": tuning,
    }
    metrics_path.write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")
    fig_paths = _save_figures(
        figures_dir, y_test, ev["test_preds"], mask_inactive, eval_models["LightGBM"], test_end
    )
    _stage(f"✓ [4/{n_steps}] Метрики та 4 графіки збережено ({time.perf_counter() - t_stage:.1f}s)")

    # 5. Production refit on all available data (Val = most recent 28 days, then Train + Val refit)
    served_models = eval_models
    served_train_end = test_start
    served_val_start = val_start
    if production_refit:
        t_stage = time.perf_counter()
        _stage(f"⏳ [5/{n_steps}] Перенавчання робочих моделей на всіх даних до кінця спостережень...")
        # Not limited by the neighbor data: the served models do not use it, and it can lag for days.
        p_train_start, p_val_start, _, p_end = compute_dynamic_splits(
            snap_ts, train_start=train_start, val_days=28, test_days=0
        )
        df_prod = build_dataset(alerts_df, neighbor_df, p_train_start, p_end, snap_ts)
        p_tr, p_va, _ = split_time_series(
            df_prod, train_start=p_train_start, val_start=p_val_start, test_start=p_end, test_end=p_end
        )
        Xp_tr, yp_tr, ycp_tr = _xy(p_tr)
        Xp_va, yp_va, ycp_va = _xy(p_va)
        served_models, prod_tuning = fit_model_suite(Xp_tr, yp_tr, ycp_tr, Xp_va, yp_va, ycp_va)
        tuning["production"] = prod_tuning
        served_train_end = p_end
        served_val_start = p_val_start
        _stage(
            f"✓ [5/{n_steps}] Робочі моделі навчено на даних до {p_end.strftime('%Y-%m-%d %H:%M')} UTC "
            f"({time.perf_counter() - t_stage:.1f}s)"
        )

    save_models(served_models, models_dir)
    metadata = {
        "model_schema": MODEL_SCHEMA,
        "library_versions": library_versions(),
        "served_models": {"onset": ONSET_MODEL, "continuation": CONTINUATION_MODEL},
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_file": snapshot.name,
        "snapshot_time_utc": snap_ts.isoformat(),
        "train_start": train_start.isoformat(),
        "val_start": val_start.isoformat(),
        "test_start": test_start.isoformat(),
        "test_end": test_end.isoformat(),
        "production_refit": bool(production_refit),
        "served_val_start": served_val_start.isoformat(),
        "served_trained_until": served_train_end.isoformat(),
        "n_features": len(X_train.columns),
        "feature_names": list(X_train.columns),
        "neighbor_feature_names": list(NEIGHBOR_FEATURE_COLUMNS),
        "brier_test": results_overall[ONSET_MODEL]["brier_score"],
        "roc_auc_test": results_overall[ONSET_MODEL]["roc_auc"],
        "onset_brier_test": results_inactive[ONSET_MODEL]["brier_score"],
        "onset_roc_auc_test": results_inactive[ONSET_MODEL]["roc_auc"],
        "onset_bss_vs_rolling_clim": results_inactive[ONSET_MODEL]["bss_vs_rolling_clim"],
        "continuation_brier_test": results_continuation.get(CONTINUATION_MODEL, {}).get("brier_score"),
        "continuation_roc_auc_test": results_continuation.get(CONTINUATION_MODEL, {}).get("roc_auc"),
    }
    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if not quiet:
        print("\n" + "=" * 102)
        print("SAVED ARTIFACTS AND FIGURES:")
        print("=" * 102)
        print(f"  - Metrics:      {metrics_path}")
        print(f"  - Metadata:     {models_dir / 'metadata.json'}")
        print(f"  - Models:       {models_dir} (served, trained until {served_train_end.isoformat()})")
        for i, fp in enumerate(fig_paths, start=1):
            print(f"  - Figure {i}:     {fp}")

    return metadata


def run_backtest(
    n_windows: int = 10,
    window_days: int = 28,
    refresh: bool = False,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    volunteer_path: Path = DEFAULT_VOLUNTEER_CSV,
    reports_dir: Path = PROJECT_ROOT / "reports",
    progress_callback: Optional[ProgressCallback] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Walk-forward (rolling-origin) backtest over ``n_windows`` consecutive Test windows.

    Window k (k = 0 newest) tests [end - (k+1)W, end - kW), validates on the preceding W,
    and trains on everything before. Models are refit from scratch for every window.
    """
    snapshot, snap_ts, alerts_df, neighbor_df = load_datasets(
        refresh, snapshots_dir, volunteer_path, progress_callback
    )
    neighbor_max_ts = neighbor_df["started_at"].max()
    _, _, _, data_end = compute_dynamic_splits(snap_ts, neighbor_max_ts=neighbor_max_ts)
    window = pd.Timedelta(days=window_days)
    min_train = pd.Timedelta(days=180)

    df_all = build_dataset(alerts_df, neighbor_df, TRAIN_START, data_end, snap_ts)

    windows: List[Dict[str, Any]] = []
    onset_rows: List[pd.DataFrame] = []
    cont_rows: List[pd.DataFrame] = []
    for k in range(n_windows):
        test_end = data_end - k * window
        test_start = test_end - window
        val_start = test_start - window
        if val_start - TRAIN_START < min_train:
            logger.warning("Stopping backtest at window %d: insufficient training history.", k)
            break
        t0 = time.perf_counter()
        tr, va, te = split_time_series(
            df_all, train_start=TRAIN_START, val_start=val_start, test_start=test_start, test_end=test_end
        )
        models, _ = fit_model_suite(*_xy(tr), *_xy(va))
        roll_cont = rolling_continuation_rate(df_all, models["cont_clim_rate"])
        ev = evaluate_suite(models, *_xy(te), roll_cont)
        inactive = ev["mask_inactive"]
        onset_rows.append(
            pd.DataFrame(ev["test_preds"], index=te.index)[inactive].assign(y=te["target"][inactive], window=k)
        )
        if ev["cont_preds"]:
            cont_rows.append(
                pd.DataFrame(ev["cont_preds"], index=te.index[~inactive]).assign(
                    y=te["target_cont"][~inactive], window=k
                )
            )
        windows.append(
            {
                "test_start": test_start.isoformat(),
                "test_end": test_end.isoformat(),
                "new_alert_onset": ev["new_alert_onset"],
                "alert_continuation_1h": ev["alert_continuation_1h"],
            }
        )
        _stage(
            f"✓ Вікно {k + 1}/{n_windows}: {test_start.strftime('%Y-%m-%d')} → {test_end.strftime('%Y-%m-%d')} "
            f"| onset BSS served vs Roll14d = {ev['new_alert_onset'][ONSET_MODEL].get('bss_vs_rolling_clim')} "
            f"({time.perf_counter() - t0:.1f}s)"
        )

    def _summarize(subset: str, ref_key: str = "bss_vs_rolling_clim") -> Dict[str, Any]:
        names = sorted({n for w in windows for n in w[subset]})
        out: Dict[str, Any] = {}
        for name in names:
            vals = [w[subset][name] for w in windows if name in w[subset]]
            bss = np.array([v.get(ref_key, np.nan) for v in vals], dtype=float)
            auc = np.array([v["roc_auc"] if isinstance(v["roc_auc"], (int, float)) else np.nan for v in vals])
            brier = np.array([v["brier_score"] for v in vals], dtype=float)
            out[name] = {
                "mean_brier": round(float(np.nanmean(brier)), 5),
                "mean_bss_vs_rolling": round(float(np.nanmean(bss)), 4),
                "std_bss_vs_rolling": round(float(np.nanstd(bss)), 4),
                "windows_beating_rolling": int(np.sum(bss > 0)),
                "mean_roc_auc": round(float(np.nanmean(auc)), 4),
                "n_windows": len(vals),
            }
        return out

    def _pooled(rows: List[pd.DataFrame], reference: str) -> Dict[str, Any]:
        if not rows:
            return {}
        frame = pd.concat(rows).sort_index()
        names = [c for c in frame.columns if c not in ("y", "window")]
        return skill_table(frame, names, target="y", reference=reference, latest_windows=LATEST_WINDOWS)

    pooled = {
        "new_alert_onset_vs_rolling_14d": _pooled(onset_rows, "RollingClimatology"),
        "alert_continuation_1h_vs_rolling_14d": _pooled(cont_rows, "ContinuationRolling14d"),
        "alert_continuation_1h_vs_duration_table": _pooled(cont_rows, "ContinuationDurationTable"),
    }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_file": snapshot.name,
        "window_days": window_days,
        "n_windows": len(windows),
        "summary_new_alert_onset": _summarize("new_alert_onset"),
        "summary_alert_continuation_1h": _summarize("alert_continuation_1h"),
        "pooled_skill": pooled,
        "windows": windows,
    }
    out_path = Path(reports_dir) / "backtest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not quiet:
        cols = ["mean_brier", "mean_bss_vs_rolling", "std_bss_vs_rolling", "windows_beating_rolling", "mean_roc_auc"]
        print("\n" + "=" * 102)
        print(f"WALK-FORWARD BACKTEST: {len(windows)} windows x {window_days} days (BSS relative to Rolling 14d)")
        print("=" * 102)
        _print_table("\n--- SUBSET A: NEW ALERT ONSET ---", summary["summary_new_alert_onset"], cols)
        _print_table("\n--- SUBSET B: CONTINUATION AT T+1h ---", summary["summary_alert_continuation_1h"], cols)
        for title, table in pooled.items():
            print(f"\n--- POOLED SKILL, 95% weekly bootstrap: {title} ---")
            for name, parts in table.items():
                cells = [
                    f"{part}: {v['bss']:+.1%} [{v['ci95'][0]:+.1%}, {v['ci95'][1]:+.1%}]{' *' if v['proven'] else ''}"
                    for part, v in parts.items()
                    if v["ci95"]
                ]
                print(f"  {name:32s} " + " | ".join(cells))
        print("  * the whole interval is above zero")
        print(f"\n  - Saved: {out_path}")
    summary["path"] = str(out_path)
    return summary


def main(argv: Optional[list[str]] = None):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stderr,
    )
    parser = argparse.ArgumentParser(description="Train and evaluate Kyiv air alert forecast models.")
    parser.add_argument(
        "-r",
        "--refresh",
        action="store_true",
        help="Force download fresh Kyiv Digital HTML and volunteer CSV before training.",
    )
    parser.add_argument(
        "--latest",
        action="store_true",
        help="Use the latest 28d from the snapshot as Test split (and preceding 28d as Val).",
    )
    parser.add_argument(
        "--no-production-refit",
        action="store_true",
        help="Serve the evaluation models instead of refitting on all available data.",
    )
    parser.add_argument(
        "--split-end",
        type=str,
        default=None,
        help="Custom UTC end boundary for Test split (e.g. '2026-10-12 14:00:00').",
    )
    args = parser.parse_args(argv)
    run_training(
        refresh=args.refresh,
        latest=args.latest,
        split_end=args.split_end,
        production_refit=not args.no_production_refit,
    )


if __name__ == "__main__":
    main()
