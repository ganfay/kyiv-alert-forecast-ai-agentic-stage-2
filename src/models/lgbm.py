"""LightGBM classifiers with pure-onset separation, regime calibration, and continuation modeling."""

import logging
from typing import Any, Dict, List, Optional, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss

logger = logging.getLogger(__name__)

NON_TREE_ONSET_COLS = {
    "kyiv_is_active_at_T",
    "kyiv_active_duration_min_at_T",
    "kyiv_onset_rate_14d",
}

NON_TREE_CONT_COLS = {
    "kyiv_is_active_at_T",
    "kyiv_last_alert_dur_decay",
    "kyiv_hours_since_last_end",
    "kyiv_onset_rate_14d",
}


CALIB_SLOPE_GRID = (0.5, 0.6, 0.75, 0.9, 1.0, 1.1, 1.25)
CALIB_SHRINK_GRID = (0.5, 0.65, 0.75, 0.85, 0.95, 1.0)
OOF_BLOCK_HOURS = 672  # 28 days
OOF_N_BLOCKS = 3


def _make_lgbm(params: Dict[str, Any], random_state: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        **params,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        verbose=-1,
        n_jobs=-1,
    )


def temporal_oof_raw(
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: List[str],
    params: Dict[str, Any],
    random_state: int = 42,
    n_blocks: int = OOF_N_BLOCKS,
    block_hours: int = OOF_BLOCK_HOURS,
    min_train_rows: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """Expanding-window out-of-time raw predictions for the last ``n_blocks`` time blocks.

    For block k, a model is trained strictly on rows before the block and predicts the block,
    so calibrators fitted on these predictions see genuinely out-of-sample raw scores of a
    model trained on (almost) the same data as the final refit model.
    Returns (oof_probs, mask) where mask marks rows that received a prediction.
    """
    oof = np.full(len(X), np.nan, dtype=float)
    if len(X) == 0 or not isinstance(X.index, pd.DatetimeIndex):
        return oof, ~np.isnan(oof)

    idx = X.index
    y_arr = np.asarray(y, dtype=int)
    end = idx.max() + pd.Timedelta(hours=1)
    block = pd.Timedelta(hours=block_hours)
    for k in range(n_blocks, 0, -1):
        b_start = end - k * block
        b_end = b_start + block
        tr = np.asarray(idx < b_start)
        te = np.asarray((idx >= b_start) & (idx < b_end))
        if int(tr.sum()) < min_train_rows or int(te.sum()) == 0 or len(np.unique(y_arr[tr])) < 2:
            continue
        clf = _make_lgbm(params, random_state)
        clf.fit(X.loc[tr, feature_names], y_arr[tr])
        oof[te] = clf.predict_proba(X.loc[te, feature_names])[:, 1]
    return oof, ~np.isnan(oof)


def _logit(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _expit(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(np.asarray(z, dtype=float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


class PlattCalibrator:
    """Parametric sigmoid probability calibration (Platt scaling)."""

    def __init__(self, C: float = 1.0):
        self.C = C
        self.lr_ = LogisticRegression(C=C, solver="lbfgs", random_state=42)

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        logits = _logit(probs).reshape(-1, 1)
        self.lr_.fit(logits, y)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        logits = _logit(probs).reshape(-1, 1)
        return self.lr_.predict_proba(logits)[:, 1]


class RegimeAwareCalibrator:
    """Stateless 1-row prior-adapted calibrator for non-stationary onset regimes.

    Learns expected raw model probability E[p_raw | prior_14d] via Ridge regression
    and adjusts log-odds relative to the causal trailing 14-day onset base rate
    without Jensen's inequality bias or is_active==1 cluster distortion.
    """

    def __init__(self, slope: float = 0.9, shrinkage: float = 0.85):
        self.slope = float(slope)
        self.shrinkage = float(shrinkage)
        self.expect_reg_ = Ridge(alpha=10.0)
        self.is_fitted_ = False

    def fit_expectation(self, raw_probs: np.ndarray, prior_14d: np.ndarray) -> "RegimeAwareCalibrator":
        x = np.asarray(prior_14d, dtype=float).reshape(-1, 1)
        y = np.asarray(raw_probs, dtype=float)
        self.expect_reg_.fit(x, y)
        self.is_fitted_ = True
        return self

    def predict(self, raw_probs: np.ndarray, prior_14d: np.ndarray) -> np.ndarray:
        if not self.is_fitted_:
            raise ValueError("RegimeAwareCalibrator has not been fitted.")
        prior_arr = np.clip(np.asarray(prior_14d, dtype=float), 0.005, 0.95)
        expected_raw = np.clip(
            self.expect_reg_.predict(prior_arr.reshape(-1, 1)),
            0.005,
            0.95,
        )
        bias_shift = _logit(prior_arr) - _logit(expected_raw)
        z_cal = (
            _logit(expected_raw)
            + self.slope * (_logit(raw_probs) - _logit(expected_raw))
            + self.shrinkage * bias_shift
        )
        return _expit(z_cal)

    def tune(
        self,
        raw_train_probs: np.ndarray,
        train_prior_14d: np.ndarray,
        raw_val_probs: np.ndarray,
        val_prior_14d: np.ndarray,
        y_val: np.ndarray,
    ) -> Tuple[float, float, float]:
        self.fit_expectation(raw_train_probs, train_prior_14d)
        return self._grid_search(raw_val_probs, val_prior_14d, y_val)

    def fit_oof(
        self,
        raw_oof_probs: np.ndarray,
        prior_14d: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[float, float, float]:
        """Fit expectation and tune slope/shrinkage on out-of-time raw predictions."""
        self.fit_expectation(raw_oof_probs, prior_14d)
        return self._grid_search(raw_oof_probs, prior_14d, y)

    def _grid_search(
        self,
        raw_probs: np.ndarray,
        prior_14d: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[float, float, float]:
        best_brier = float("inf")
        best_slope = self.slope
        best_shrink = self.shrinkage

        for slope in CALIB_SLOPE_GRID:
            for shrink in CALIB_SHRINK_GRID:
                self.slope = slope
                self.shrinkage = shrink
                preds = self.predict(raw_probs, prior_14d)
                score = float(brier_score_loss(y, preds))
                if score < best_brier:
                    best_brier = score
                    best_slope = slope
                    best_shrink = shrink

        self.slope = best_slope
        self.shrinkage = best_shrink
        return best_brier, best_slope, best_shrink


class CalibratedLightGBM:
    """LightGBM onset classifier trained strictly on inactive T with regime-aware calibration.

    When kyiv_is_active_at_T == 1, any active alert already intersects [T, T+1h),
    so predict_proba deterministically outputs 1.0 (clipped to 1 - 1e-6).
    """

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        use_calibration: bool = True,
        refit_on_val: bool = True,
        random_state: int = 42,
        exclude_cols: Optional[List[str]] = None,
    ):
        self.params = params or {
            "n_estimators": 80,
            "learning_rate": 0.03,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 150,
        }
        self.use_calibration = use_calibration
        self.refit_on_val = refit_on_val
        self.random_state = random_state
        self.exclude_cols = list(exclude_cols or [])

        self.model_: Optional[lgb.LGBMClassifier] = None
        self.calibrator_: Optional[Any] = None
        self.feature_names_: List[str] = []

    @staticmethod
    def _filter_inactive(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        if "kyiv_is_active_at_T" in X.columns:
            mask = (X["kyiv_is_active_at_T"] == 0).to_numpy()
            if int(mask.sum()) >= 10:
                return X.loc[mask], y.loc[mask]
        return X, y

    def fit_and_tune(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        param_candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Train LightGBM on inactive Train hours, tune after calibration on inactive Val,
        and refit on Train + Val inactive hours.
        """
        X_tr0, y_tr0 = self._filter_inactive(X_train, y_train)
        X_va0, y_va0 = self._filter_inactive(X_val, y_val)

        excluded = NON_TREE_ONSET_COLS | set(getattr(self, "exclude_cols", []))
        tree_cols = [c for c in X_train.columns if c not in excluded]
        self.feature_names_ = tree_cols if tree_cols else list(X_train.columns)

        if param_candidates is None:
            param_candidates = [
                {"n_estimators": 80, "learning_rate": 0.03, "num_leaves": 7, "max_depth": 3, "min_child_samples": 150},
                {"n_estimators": 100, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4, "min_child_samples": 120},
                {"n_estimators": 150, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4, "min_child_samples": 100},
                {"n_estimators": 200, "learning_rate": 0.03, "num_leaves": 31, "max_depth": 6, "min_child_samples": 100},
                {"n_estimators": 120, "learning_rate": 0.02, "num_leaves": 15, "max_depth": 4, "min_child_samples": 150},
            ]

        best_score = float("inf")
        best_raw_brier = float("inf")
        best_params = param_candidates[0]
        best_model = None
        best_calibrator: Optional[Any] = None

        has_prior_col = "kyiv_onset_rate_14d" in X_tr0.columns and "kyiv_onset_rate_14d" in X_va0.columns
        logger.info("Tuning pure-onset LightGBM across %d candidate configurations...", len(param_candidates))

        for p in param_candidates:
            clf = _make_lgbm(p, self.random_state)
            clf.fit(X_tr0[self.feature_names_], y_tr0)
            raw_val = clf.predict_proba(X_va0[self.feature_names_])[:, 1]
            raw_val_brier = float(brier_score_loss(y_va0, raw_val))

            cand_cal: Optional[Any] = None
            score = raw_val_brier

            if self.use_calibration and has_prior_col and len(X_va0) >= 20:
                raw_tr = clf.predict_proba(X_tr0[self.feature_names_])[:, 1]
                cal = RegimeAwareCalibrator()
                cal_brier, slope, shrink = cal.tune(
                    raw_tr,
                    X_tr0["kyiv_onset_rate_14d"].to_numpy(),
                    raw_val,
                    X_va0["kyiv_onset_rate_14d"].to_numpy(),
                    y_va0.to_numpy(),
                )
                cand_cal = cal
                score = cal_brier
                logger.info(
                    "Params %s -> Val0 Raw Brier: %.5f | Cal Brier: %.5f (slope=%.2f, shrink=%.2f)",
                    p,
                    raw_val_brier,
                    cal_brier,
                    slope,
                    shrink,
                )
            elif self.use_calibration and len(np.unique(y_va0)) > 1:
                cal = PlattCalibrator(C=1.0).fit(raw_val, y_va0.to_numpy())
                cal_brier = float(brier_score_loss(y_va0, cal.predict(raw_val)))
                if cal_brier <= raw_val_brier:
                    cand_cal = cal
                    score = cal_brier
                logger.info("Params %s -> Val0 Platt Brier: %.5f", p, score)
            else:
                logger.info("Params %s -> Val0 Raw Brier: %.5f", p, score)

            if score < best_score:
                best_score = score
                best_raw_brier = raw_val_brier
                best_params = p
                best_model = clf
                best_calibrator = cand_cal

        self.params = best_params
        self.model_ = best_model
        self.calibrator_ = best_calibrator if self.use_calibration else None

        did_refit = False
        if self.refit_on_val and len(X_va0) > 0 and not X_train.index.equals(X_val.index):
            X_full0 = pd.concat([X_tr0, X_va0])
            y_full0 = pd.concat([y_tr0, y_va0])
            refit_clf = _make_lgbm(best_params, self.random_state)
            refit_clf.fit(X_full0[self.feature_names_], y_full0)
            self.model_ = refit_clf
            did_refit = True

            self.calibrator_ = self._recalibrate_after_refit(X_full0, y_full0, best_params)

        return {
            "best_params": self.params,
            "val_brier_raw": best_raw_brier,
            "val_brier_calibrated": best_score,
            "calibration_slope": (
                self.calibrator_.slope if isinstance(self.calibrator_, RegimeAwareCalibrator) else None
            ),
            "calibration_shrinkage": (
                self.calibrator_.shrinkage if isinstance(self.calibrator_, RegimeAwareCalibrator) else None
            ),
            "refit_on_val": did_refit,
        }

    def _recalibrate_after_refit(
        self,
        X_full: pd.DataFrame,
        y_full: pd.Series,
        params: Dict[str, Any],
    ) -> Optional[Any]:
        """Refit the selected calibrator on out-of-time raw scores matching the refit model.

        The Val-tuned calibrator maps raw scores of a Train-only model; after the Train + Val
        refit, raw scores shift, so the mapping is re-estimated on expanding-window OOF
        predictions (never on in-sample scores of the final model).
        """
        cal = self.calibrator_
        if cal is None:
            return None
        oof, mask = temporal_oof_raw(X_full, y_full, self.feature_names_, params, self.random_state)
        y_oof = y_full.to_numpy()[mask]
        if int(mask.sum()) < 20 or len(np.unique(y_oof)) < 2:
            logger.warning("Too few OOF rows to recalibrate after refit; keeping Val-tuned calibrator.")
            return cal
        if isinstance(cal, RegimeAwareCalibrator) and "kyiv_onset_rate_14d" in X_full.columns:
            new_cal = RegimeAwareCalibrator(slope=cal.slope, shrinkage=cal.shrinkage)
            new_cal.fit_oof(oof[mask], X_full["kyiv_onset_rate_14d"].to_numpy()[mask], y_oof)
            return new_cal
        if isinstance(cal, PlattCalibrator):
            return PlattCalibrator(C=cal.C).fit(oof[mask], y_oof)
        return cal

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise ValueError("Model has not been fitted.")

        out = np.ones(len(X), dtype=float)
        if "kyiv_is_active_at_T" in X.columns:
            inact_mask = (X["kyiv_is_active_at_T"].to_numpy() == 0.0)
        else:
            inact_mask = np.ones(len(X), dtype=bool)

        if np.any(inact_mask):
            X_inact = X.loc[inact_mask]
            raw_probs = self.model_.predict_proba(X_inact[self.feature_names_])[:, 1]
            if isinstance(self.calibrator_, RegimeAwareCalibrator) and "kyiv_onset_rate_14d" in X_inact.columns:
                out[inact_mask] = self.calibrator_.predict(
                    raw_probs,
                    X_inact["kyiv_onset_rate_14d"].to_numpy(),
                )
            elif isinstance(self.calibrator_, PlattCalibrator):
                out[inact_mask] = self.calibrator_.predict(raw_probs)
            else:
                out[inact_mask] = raw_probs

        return np.clip(out, 1e-6, 1.0 - 1e-6)

    def predict_proba_raw(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise ValueError("Model has not been fitted.")

        out = np.ones(len(X), dtype=float)
        if "kyiv_is_active_at_T" in X.columns:
            inact_mask = (X["kyiv_is_active_at_T"].to_numpy() == 0.0)
        else:
            inact_mask = np.ones(len(X), dtype=bool)

        if np.any(inact_mask):
            X_inact = X.loc[inact_mask]
            out[inact_mask] = self.model_.predict_proba(X_inact[self.feature_names_])[:, 1]

        return np.clip(out, 1e-6, 1.0 - 1e-6)

    @property
    def feature_importances_(self) -> pd.DataFrame:
        if self.model_ is None:
            return pd.DataFrame()
        return pd.DataFrame(
            {
                "feature": self.feature_names_,
                "importance_split": self.model_.feature_importances_,
                "importance_gain": self.model_.booster_.feature_importance(importance_type="gain"),
            }
        ).sort_values("importance_gain", ascending=False).reset_index(drop=True)


class AlertContinuationModel:
    """Dedicated LightGBM model for Subset B: P(alert still active at T+1h | active at T)."""

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        use_calibration: bool = True,
        refit_on_val: bool = True,
        random_state: int = 42,
        exclude_cols: Optional[List[str]] = None,
    ):
        self.params = params or {
            "n_estimators": 80,
            "learning_rate": 0.03,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 40,
        }
        self.use_calibration = use_calibration
        self.refit_on_val = refit_on_val
        self.random_state = random_state
        self.exclude_cols = list(exclude_cols or [])

        self.model_: Optional[lgb.LGBMClassifier] = None
        self.calibrator_: Optional[PlattCalibrator] = None
        self.feature_names_: List[str] = []

    @staticmethod
    def _filter_active(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        if "kyiv_is_active_at_T" in X.columns:
            mask = (X["kyiv_is_active_at_T"] == 1).to_numpy()
            if int(mask.sum()) >= 10:
                return X.loc[mask], y.loc[mask]
        return X, y

    def fit_and_tune(
        self,
        X_train: pd.DataFrame,
        y_train_cont: pd.Series,
        X_val: pd.DataFrame,
        y_val_cont: pd.Series,
        param_candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        X_tr1, y_tr1 = self._filter_active(X_train, y_train_cont)
        X_va1, y_va1 = self._filter_active(X_val, y_val_cont)

        excluded = NON_TREE_CONT_COLS | set(getattr(self, "exclude_cols", []))
        cont_cols = [c for c in X_train.columns if c not in excluded]
        self.feature_names_ = cont_cols if cont_cols else list(X_train.columns)

        if param_candidates is None:
            param_candidates = [
                {"n_estimators": 60, "learning_rate": 0.03, "num_leaves": 7, "max_depth": 3, "min_child_samples": 40},
                {"n_estimators": 100, "learning_rate": 0.03, "num_leaves": 7, "max_depth": 3, "min_child_samples": 80},
                {"n_estimators": 80, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4, "min_child_samples": 60},
                {"n_estimators": 100, "learning_rate": 0.02, "num_leaves": 15, "max_depth": 4, "min_child_samples": 80},
            ]

        best_score = float("inf")
        best_raw_brier = float("inf")
        best_params = param_candidates[0]
        best_model = None
        best_cal: Optional[PlattCalibrator] = None

        for p in param_candidates:
            clf = _make_lgbm(p, self.random_state)
            clf.fit(X_tr1[self.feature_names_], y_tr1)
            raw_val = clf.predict_proba(X_va1[self.feature_names_])[:, 1]
            raw_brier = float(brier_score_loss(y_va1, raw_val))
            score = raw_brier
            cand_cal: Optional[PlattCalibrator] = None

            if self.use_calibration and len(np.unique(y_va1)) > 1 and len(X_va1) >= 20:
                cal = PlattCalibrator(C=0.5).fit(raw_val, y_va1.to_numpy())
                cal_brier = float(brier_score_loss(y_va1, cal.predict(raw_val)))
                if cal_brier < raw_brier - 1e-4:
                    cand_cal = cal
                    score = cal_brier

            if score < best_score:
                best_score = score
                best_raw_brier = raw_brier
                best_params = p
                best_model = clf
                best_cal = cand_cal

        self.params = best_params
        self.model_ = best_model
        self.calibrator_ = best_cal if self.use_calibration else None

        did_refit = False
        if self.refit_on_val and len(X_va1) > 0 and not X_train.index.equals(X_val.index):
            X_full1 = pd.concat([X_tr1, X_va1])
            y_full1 = pd.concat([y_tr1, y_va1])
            refit_clf = _make_lgbm(best_params, self.random_state)
            refit_clf.fit(X_full1[self.feature_names_], y_full1)
            self.model_ = refit_clf
            did_refit = True

            if self.calibrator_ is not None:
                oof, mask = temporal_oof_raw(
                    X_full1, y_full1, self.feature_names_, best_params, self.random_state,
                    min_train_rows=50,
                )
                y_oof = y_full1.to_numpy()[mask]
                if int(mask.sum()) >= 20 and len(np.unique(y_oof)) > 1:
                    self.calibrator_ = PlattCalibrator(C=self.calibrator_.C).fit(oof[mask], y_oof)
                else:
                    logger.warning("Too few OOF rows to recalibrate continuation model; keeping Val calibrator.")

        return {
            "best_params": self.params,
            "val_brier_raw": best_raw_brier,
            "val_brier_calibrated": best_score,
            "refit_on_val": did_refit,
        }

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise ValueError("Continuation model has not been fitted.")
        raw_probs = self.model_.predict_proba(X[self.feature_names_])[:, 1]
        if self.calibrator_ is not None:
            probs = self.calibrator_.predict(raw_probs)
        else:
            probs = raw_probs
        return np.clip(probs, 1e-6, 1.0 - 1e-6)
