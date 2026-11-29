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
        best_brier = float("inf")
        best_slope = self.slope
        best_shrink = self.shrinkage

        for slope in (0.75, 0.9, 1.0):
            for shrink in (0.75, 0.85, 0.95):
                self.slope = slope
                self.shrinkage = shrink
                preds = self.predict(raw_val_probs, val_prior_14d)
                score = float(brier_score_loss(y_val, preds))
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

        tree_cols = [c for c in X_train.columns if c not in NON_TREE_ONSET_COLS]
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
            clf = lgb.LGBMClassifier(
                **p,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                verbose=-1,
                n_jobs=-1,
            )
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
            refit_clf = lgb.LGBMClassifier(
                **best_params,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                verbose=-1,
                n_jobs=-1,
            )
            refit_clf.fit(X_full0[self.feature_names_], y_full0)
            self.model_ = refit_clf
            did_refit = True

            if isinstance(self.calibrator_, RegimeAwareCalibrator) and "kyiv_onset_rate_14d" in X_full0.columns:
                raw_full = self.model_.predict_proba(X_full0[self.feature_names_])[:, 1]
                self.calibrator_.fit_expectation(
                    raw_full,
                    X_full0["kyiv_onset_rate_14d"].to_numpy(),
                )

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

        cont_cols = [c for c in X_train.columns if c not in NON_TREE_CONT_COLS]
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
            clf = lgb.LGBMClassifier(
                **p,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                verbose=-1,
                n_jobs=-1,
            )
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
            refit_clf = lgb.LGBMClassifier(
                **best_params,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                verbose=-1,
                n_jobs=-1,
            )
            refit_clf.fit(X_full1[self.feature_names_], y_full1)
            self.model_ = refit_clf
            did_refit = True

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
