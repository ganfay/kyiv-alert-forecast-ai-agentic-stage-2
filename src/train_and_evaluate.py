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
"""

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
from src.features.builder import build_feature_matrix
from src.models import (
    AlertContinuationModel,
    CalibratedLightGBM,
    ClimatologyBaseline,
    LogisticRegressionModel,
    PersistenceBaseline,
    RollingClimatologyBaseline,
)
from src.models.lgbm import NON_TREE_CONT_COLS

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


def _prep_cont_lr_df(X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = X[cols].copy()
    for col in cols:
        if col not in {"hour_sin", "hour_cos", "is_weekend_kyiv"}:
            df[col] = np.log1p(np.maximum(0.0, df[col].to_numpy(dtype=float)))
    return df


def _stage(msg: str) -> None:
    """Write a clean training stage progress line to stderr."""
    print(msg, file=sys.stderr, flush=True)


def run_training(
    refresh: bool = False,
    latest: bool = False,
    split_end: Optional[str] = None,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    volunteer_path: Path = DEFAULT_VOLUNTEER_CSV,
    reports_dir: Path = PROJECT_ROOT / "reports",
    progress_callback: Optional[ProgressCallback] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run full data ingestion, feature extraction, training, evaluation, and plotting."""
    figures_dir = Path(reports_dir) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path(reports_dir) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(reports_dir) / "metrics_test.json"

    # 1. Ingest & Sync Data
    t_stage = time.perf_counter()
    _stage("⏳ [1/4] Завантаження та синхронізація датасетів...")
    logger.info("Syncing datasets (refresh=%s)...", refresh)
    snapshot, neighbor_csv = sync_datasets(
        snapshots_dir=snapshots_dir,
        volunteer_path=volunteer_path,
        force_fetch=refresh,
        progress_callback=progress_callback,
    )
    snap_ts = pd.Timestamp(parse_snapshot_timestamp(snapshot))

    alerts_df = parse_kyiv_digital_html(snapshot)
    neighbor_df = parse_volunteer_neighbor_starts(neighbor_csv)
    if alerts_df.empty:
        raise RuntimeError(f"Parsed 0 Kyiv alerts from snapshot {snapshot}.")
    if neighbor_df.empty:
        raise RuntimeError(f"Parsed 0 neighbor alert starts from {neighbor_csv}.")

    logger.info(
        "Parsed %d Kyiv alerts (snapshot %s) and %d neighbor starts.",
        len(alerts_df),
        snap_ts.isoformat(),
        len(neighbor_df),
    )
    _stage(
        f"✓ [1/4] Дані готові: {len(alerts_df)} тривог Києва, "
        f"{len(neighbor_df)} стартів сусідів ({time.perf_counter() - t_stage:.1f}s)"
    )

    # 2. Build Grid & Targets + Causal Feature Matrix
    t_stage = time.perf_counter()
    neighbor_max_ts = neighbor_df["started_at"].max()
    train_start, val_start, test_start, test_end = _resolve_split_boundaries(
        snap_ts, neighbor_max_ts=neighbor_max_ts, latest=latest, split_end=split_end
    )
    logger.info("Building hourly grid [%s to %s)...", train_start, test_end)
    grid = make_hourly_grid(train_start, test_end)
    _stage(f"⏳ [2/4] Побудова каузальних фіч для {len(grid)} годин...")
    y_all = compute_target(grid, alerts_df, snapshot_time_utc=snap_ts)
    y_cont_all = compute_continuation_target(grid, alerts_df, snapshot_time_utc=snap_ts)

    logger.info("Extracting causal features for %d hourly steps...", len(grid))
    X_all = build_feature_matrix(grid, alerts_df, neighbor_df)

    df_all = X_all.copy()
    df_all["target"] = y_all
    df_all["target_cont"] = y_cont_all

    # 4. Strict Chronological Split
    logger.info("Splitting dataset into Train, Val, Test...")
    train_df, val_df, test_df = split_time_series(
        df_all,
        train_start=train_start,
        val_start=val_start,
        test_start=test_start,
        test_end=test_end,
    )

    drop_targets = ["target", "target_cont"]
    X_train, y_train, y_cont_train = (
        train_df.drop(columns=drop_targets),
        train_df["target"],
        train_df["target_cont"],
    )
    X_val, y_val, y_cont_val = (
        val_df.drop(columns=drop_targets),
        val_df["target"],
        val_df["target_cont"],
    )
    X_test, y_test, y_cont_test = (
        test_df.drop(columns=drop_targets),
        test_df["target"],
        test_df["target_cont"],
    )

    logger.info(
        "Train: %d hours (pos: %.1f%%) | Val: %d hours (pos: %.1f%%) | Test: %d hours (pos: %.1f%%)",
        len(X_train),
        y_train.mean() * 100,
        len(X_val),
        y_val.mean() * 100,
        len(X_test),
        y_test.mean() * 100,
    )
    _stage(
        f"✓ [2/4] Матрицю фіч побудовано ({X_all.shape[1]} фіч, "
        f"{time.perf_counter() - t_stage:.1f}s)"
    )

    # 5. Fit Models for [T, T+1h)
    t_stage = time.perf_counter()
    _stage("⏳ [3/4] Навчання та калібрування моделей (Baselines, Logistic, LightGBM + Continuation)...")
    models = {}

    logger.info("Fitting Climatology baseline...")
    clim = ClimatologyBaseline().fit(X_train, y_train)
    models["Climatology"] = clim

    logger.info("Fitting Rolling Climatology (14d) baseline...")
    rclim = RollingClimatologyBaseline().fit(X_train, y_train)
    models["RollingClimatology"] = rclim

    logger.info("Fitting Persistence baseline...")
    pers = PersistenceBaseline().fit(X_train, y_train)
    models["Persistence"] = pers

    logger.info("Fitting pure-onset Logistic Regression...")
    lr = LogisticRegressionModel().fit_and_calibrate(X_train, y_train, X_val, y_val)
    models["LogisticRegression"] = lr

    logger.info("Fitting, tuning, and calibrating pure-onset LightGBM...")
    lgbm = CalibratedLightGBM()
    tune_res = lgbm.fit_and_tune(X_train, y_train, X_val, y_val)
    logger.info("LightGBM best validation result: %s", tune_res)
    models["LightGBM"] = lgbm

    # 6. Fit Subset B Continuation Models (active at T -> still active at T+1h)
    logger.info("Fitting AlertContinuationModel for Subset B (active at T -> still active at T+1h)...")
    cont_lgbm = AlertContinuationModel()
    cont_tune_res = cont_lgbm.fit_and_tune(X_train, y_cont_train, X_val, y_cont_val)
    logger.info("Continuation LightGBM result: %s", cont_tune_res)

    # Save model artifacts
    joblib.dump(lgbm, models_dir / "lightgbm_calibrated.joblib")
    joblib.dump(cont_lgbm, models_dir / "continuation_lightgbm.joblib")
    joblib.dump(clim, models_dir / "climatology_baseline.joblib")
    joblib.dump(rclim, models_dir / "rolling_climatology_baseline.joblib")
    joblib.dump(pers, models_dir / "persistence_baseline.joblib")
    joblib.dump(lr, models_dir / "logistic_regression.joblib")
    _stage(f"✓ [3/4] Моделі навчено та збережено ({time.perf_counter() - t_stage:.1f}s)")

    # 7. Evaluate on Test Split
    t_stage = time.perf_counter()
    _stage(f"⏳ [4/4] Оцінка на Test ({len(X_test)} год) та побудова графіків...")
    logger.info("Evaluating all models on Test split (%s to %s)...", test_start, test_end)
    test_preds = {name: m.predict_proba(X_test) for name, m in models.items()}

    clim_test_brier = brier_score_loss(y_test, test_preds["Climatology"], pos_label=1)
    rclim_test_brier = brier_score_loss(y_test, test_preds["RollingClimatology"], pos_label=1)

    mask_inactive = (X_test["kyiv_is_active_at_T"] == 0).values
    mask_active = (X_test["kyiv_is_active_at_T"] == 1).values

    clim_inact_brier = brier_score_loss(
        y_test[mask_inactive], test_preds["Climatology"][mask_inactive], pos_label=1
    )
    rclim_inact_brier = brier_score_loss(
        y_test[mask_inactive], test_preds["RollingClimatology"][mask_inactive], pos_label=1
    )

    results_overall = {}
    results_inactive = {}
    for name, p in test_preds.items():
        results_overall[name] = compute_metrics(
            y_test.values,
            p,
            climatology_brier=clim_test_brier,
            rolling_clim_brier=rclim_test_brier,
        )
        results_inactive[name] = compute_metrics(
            y_test.values[mask_inactive],
            p[mask_inactive],
            climatology_brier=clim_inact_brier,
            rolling_clim_brier=rclim_inact_brier,
        )

    # Evaluate Subset B Continuation models on active hours
    mask_tr_act = (X_train["kyiv_is_active_at_T"] == 1).to_numpy()
    mask_va_act = (X_val["kyiv_is_active_at_T"] == 1).to_numpy()
    X_te_act = X_test.loc[mask_active]
    y_te_cont = y_cont_test.loc[mask_active].to_numpy()

    p_cont_hist = float(y_cont_train.loc[mask_tr_act].mean()) if mask_tr_act.any() else 0.5
    cont_preds = {
        "ContinuationClimatology": np.full(len(X_te_act), p_cont_hist, dtype=float),
    }

    # Causal rolling 14d continuation rate from completed active hours [T-336h, T-1h]
    act_mask_all = (df_all["kyiv_is_active_at_T"] == 1).astype(float)
    cont_hit_all = ((df_all["kyiv_is_active_at_T"] == 1) & (df_all["target_cont"] == 1)).astype(float)
    roll_cont_series = (
        cont_hit_all.shift(1).rolling(336, min_periods=12).sum()
        / act_mask_all.shift(1).rolling(336, min_periods=12).sum().replace(0, np.nan)
    ).fillna(p_cont_hist).clip(0.05, 0.95)
    cont_preds["ContinuationRolling14d"] = roll_cont_series.loc[X_te_act.index].to_numpy()

    # Continuation Logistic Regression
    cont_lr_cols = [
        c
        for c in X_train.columns
        if c not in NON_TREE_CONT_COLS and c not in {"hour_of_day_kyiv", "day_of_week_kyiv"}
    ]
    X_trva_act = pd.concat([X_train.loc[mask_tr_act], X_val.loc[mask_va_act]])
    y_trva_cont = pd.concat([y_cont_train.loc[mask_tr_act], y_cont_val.loc[mask_va_act]])
    cont_lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.2, max_iter=1000, random_state=42)),
        ]
    )
    cont_lr.fit(_prep_cont_lr_df(X_trva_act, cont_lr_cols), y_trva_cont)
    cont_preds["ContinuationLogistic"] = np.clip(
        cont_lr.predict_proba(_prep_cont_lr_df(X_te_act, cont_lr_cols))[:, 1],
        1e-6,
        1.0 - 1e-6,
    )
    cont_preds["ContinuationLightGBM"] = cont_lgbm.predict_proba(X_te_act)

    cont_clim_brier = brier_score_loss(y_te_cont, cont_preds["ContinuationClimatology"], pos_label=1)
    cont_roll_brier = brier_score_loss(y_te_cont, cont_preds["ContinuationRolling14d"], pos_label=1)
    results_continuation = {
        name: compute_metrics(
            y_te_cont,
            p,
            climatology_brier=cont_clim_brier,
            rolling_clim_brier=cont_roll_brier,
        )
        for name, p in cont_preds.items()
    }

    # 8. Print Terminal Summary Tables
    if not quiet:
        print("\n" + "=" * 102)
        print(
            f"TEST EVALUATION REPORT ({test_start.strftime('%Y-%m-%d %H:%M')} to "
            f"{test_end.strftime('%Y-%m-%d %H:%M')} UTC, {len(X_test)} HOURS)"
        )
        print("=" * 102)

        print(f"\n--- 1. OVERALL TEST METRICS [T, T+1h) (ALL {len(X_test)} HOURS) ---")
        df_res_overall = pd.DataFrame(results_overall).T
        print(
            df_res_overall[
                [
                    "brier_score",
                    "brier_skill_score",
                    "bss_vs_rolling_clim",
                    "roc_auc",
                    "pr_auc",
                    "log_loss",
                ]
            ].to_string()
        )

        print(
            f"\n--- 2. SUBSET A: NEW ALERT ONSET (kyiv_is_active_at_T == 0) "
            f"[N = {mask_inactive.sum()} hours] ---"
        )
        df_res_inactive = pd.DataFrame(results_inactive).T
        print(
            df_res_inactive[
                [
                    "brier_score",
                    "brier_skill_score",
                    "bss_vs_rolling_clim",
                    "roc_auc",
                    "pr_auc",
                    "log_loss",
                    "positive_rate",
                ]
            ].to_string()
        )

        print(
            f"\n--- 3. SUBSET B: ALERT CONTINUATION AT T+1h (kyiv_is_active_at_T == 1) "
            f"[N = {mask_active.sum()} hours] ---"
        )
        df_res_cont = pd.DataFrame(results_continuation).T
        print(
            df_res_cont[
                [
                    "brier_score",
                    "brier_skill_score",
                    "bss_vs_rolling_clim",
                    "roc_auc",
                    "pr_auc",
                    "log_loss",
                    "positive_rate",
                ]
            ].to_string()
        )

    # Save metrics JSON & model metadata
    metrics_summary = {
        "overall": results_overall,
        "new_alert_onset": results_inactive,
        "alert_continuation_1h": results_continuation,
        "tuning_onset": tune_res,
        "tuning_continuation": cont_tune_res,
    }
    metrics_path.write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_file": snapshot.name,
        "snapshot_time_utc": snap_ts.isoformat(),
        "train_start": train_start.isoformat(),
        "val_start": val_start.isoformat(),
        "test_start": test_start.isoformat(),
        "test_end": test_end.isoformat(),
        "n_features": len(X_train.columns),
        "feature_names": list(X_train.columns),
        "brier_test": results_overall["LightGBM"]["brier_score"],
        "roc_auc_test": results_overall["LightGBM"]["roc_auc"],
        "onset_brier_test": results_inactive["LightGBM"]["brier_score"],
        "onset_roc_auc_test": results_inactive["LightGBM"]["roc_auc"],
        "onset_bss_vs_rolling_clim": results_inactive["LightGBM"]["bss_vs_rolling_clim"],
        "continuation_brier_test": results_continuation["ContinuationLightGBM"]["brier_score"],
        "continuation_roc_auc_test": results_continuation["ContinuationLightGBM"]["roc_auc"],
    }
    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 9. Generate & Save Figures
    logger.info("Generating figures in %s...", figures_dir)
    plt.style.use(
        "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    )

    colors = {
        "Climatology": "gray",
        "RollingClimatology": "#8c564b",
        "Persistence": "orange",
        "LogisticRegression": "blue",
        "LightGBM": "green",
    }

    # Figure 1: ROC & PR Curves on Subset A (New Alert Onset — the non-trivial ML task)
    y_te_inact = y_test.values[mask_inactive]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for name in ("Climatology", "RollingClimatology", "LogisticRegression", "LightGBM"):
        p_sub = test_preds[name][mask_inactive]
        fpr, tpr, _ = roc_curve(y_te_inact, p_sub)
        auc_val = roc_auc_score(y_te_inact, p_sub)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", color=colors[name], lw=2)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curve — Subset A: New Alert Onset (28 Days)", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate", fontsize=11)
    axes[0].set_ylabel("True Positive Rate", fontsize=11)
    axes[0].legend(loc="lower right")

    for name in ("Climatology", "RollingClimatology", "LogisticRegression", "LightGBM"):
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
    for name in ("Climatology", "RollingClimatology", "LogisticRegression", "LightGBM"):
        prob_true, prob_pred = calibration_curve(y_test, test_preds[name], n_bins=8, strategy="uniform")
        axes[0].plot(prob_pred, prob_true, marker="o", label=name, color=colors[name], lw=2)
    axes[0].plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated", alpha=0.7)
    axes[0].set_title("Calibration Curve — Overall Test Split", fontsize=12.5, fontweight="bold")
    axes[0].set_xlabel("Mean Predicted Probability", fontsize=11)
    axes[0].set_ylabel("Fraction of Positives", fontsize=11)
    axes[0].legend(loc="upper left")

    for name in ("Climatology", "RollingClimatology", "LogisticRegression", "LightGBM"):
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
    p_lgbm_sub = test_preds["LightGBM"][t_mask]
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
    ax.plot(t_idx, p_lgbm_sub, label="LightGBM (Regime-Calibrated)", color="darkgreen", lw=2)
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

    _stage(
        f"✓ [4/4] Готово! Метрики та 4 графіки збережено ({time.perf_counter() - t_stage:.1f}s)"
    )

    if not quiet:
        print("\n" + "=" * 102)
        print("SAVED ARTIFACTS AND FIGURES:")
        print("=" * 102)
        print(f"  - Metrics:      {metrics_path}")
        print(f"  - Metadata:     {models_dir / 'metadata.json'}")
        print(f"  - Onset Model:  {models_dir / 'lightgbm_calibrated.joblib'}")
        print(f"  - Cont Model:   {models_dir / 'continuation_lightgbm.joblib'}")
        print(f"  - Figure 1:     {fig1_path}")
        print(f"  - Figure 2:     {fig2_path}")
        print(f"  - Figure 3:     {fig3_path}")
        print(f"  - Figure 4:     {fig4_path}")

    return metadata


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
        "--split-end",
        type=str,
        default=None,
        help="Custom UTC end boundary for Test split (e.g. '2026-10-12 14:00:00').",
    )
    args = parser.parse_args(argv)
    run_training(refresh=args.refresh, latest=args.latest, split_end=args.split_end)


if __name__ == "__main__":
    main()
