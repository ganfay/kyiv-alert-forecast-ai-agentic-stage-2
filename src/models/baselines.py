"""Baseline models for Kyiv air alert probability forecasting."""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.lgbm import RegimeAwareCalibrator

_LR_EXCLUDED_COLS = {
    "kyiv_is_active_at_T",
    "kyiv_active_duration_min_at_T",
    "kyiv_onset_rate_14d",
    "hour_of_day_kyiv",
    "day_of_week_kyiv",
}
_LR_RAW_CYCLICAL_COLS = {"hour_sin", "hour_cos", "is_weekend_kyiv"}


class ClimatologyBaseline:
    """Predicts alert probability based on historical hourly base rate by hour-of-day in Kyiv time."""

    def __init__(self):
        self.hourly_rates_: Dict[int, float] = {}
        self.global_rate_: float = 0.14

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ClimatologyBaseline":
        self.global_rate_ = float(y.mean())
        df = pd.DataFrame({"hour": X["hour_of_day_kyiv"].astype(int), "y": y})
        grouped = df.groupby("hour")["y"].mean().to_dict()
        self.hourly_rates_ = {h: grouped.get(h, self.global_rate_) for h in range(24)}
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        hours = X["hour_of_day_kyiv"].astype(int).values
        probs = np.array([self.hourly_rates_.get(h, self.global_rate_) for h in hours], dtype=float)
        return np.clip(probs, 1e-6, 1.0 - 1e-6)


class RollingClimatologyBaseline:
    """Causal trailing 14-day onset base rate baseline for non-stationary alert regimes."""

    def __init__(self):
        self.fallback_rate_: float = 0.058

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RollingClimatologyBaseline":
        if "kyiv_is_active_at_T" in X.columns:
            inact_mask = (X["kyiv_is_active_at_T"] == 0).to_numpy()
            if int(inact_mask.sum()) > 0:
                self.fallback_rate_ = float(y.loc[inact_mask].mean())
                return self
        self.fallback_rate_ = float(y.mean())
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if "kyiv_onset_rate_14d" in X.columns:
            base = X["kyiv_onset_rate_14d"].to_numpy(dtype=float)
        else:
            base = np.full(len(X), self.fallback_rate_, dtype=float)

        if "kyiv_is_active_at_T" in X.columns:
            is_act = (X["kyiv_is_active_at_T"].to_numpy() == 1.0)
            probs = np.where(is_act, 1.0, base)
        else:
            probs = base
        return np.clip(probs, 1e-6, 1.0 - 1e-6)


class PersistenceBaseline:
    """Predicts alert probability conditioned strictly on whether an alert is already active at moment T."""

    def __init__(self):
        self.p_active_: float = 0.95
        self.p_inactive_: float = 0.05

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PersistenceBaseline":
        is_active = X["kyiv_is_active_at_T"].astype(int)
        mask_active = is_active == 1
        mask_inactive = is_active == 0

        self.p_active_ = float(y[mask_active].mean()) if mask_active.sum() > 0 else 0.9
        self.p_inactive_ = float(y[mask_inactive].mean()) if mask_inactive.sum() > 0 else 0.05
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        is_active = X["kyiv_is_active_at_T"].astype(int).values
        probs = np.where(is_active == 1, self.p_active_, self.p_inactive_).astype(float)
        return np.clip(probs, 1e-6, 1.0 - 1e-6)


class LogisticRegressionModel:
    """Pure-onset L2-regularized logistic regression with log1p transforms & regime calibration."""

    def __init__(self, C: float = 0.2, random_state: int = 42, exclude_cols: Optional[List[str]] = None):
        self.exclude_cols = list(exclude_cols or [])
        self.C = C
        self.random_state = random_state
        self.feature_names_: List[str] = []
        self.calibrator_: Optional[RegimeAwareCalibrator] = None
        self.pipeline_ = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=C, max_iter=1000, random_state=random_state)),
            ]
        )

    @staticmethod
    def _filter_inactive(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        if "kyiv_is_active_at_T" in X.columns:
            mask = (X["kyiv_is_active_at_T"] == 0).to_numpy()
            if int(mask.sum()) >= 10:
                return X.loc[mask], y.loc[mask]
        return X, y

    def _prepare_design_matrix(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[self.feature_names_].copy()
        for col in self.feature_names_:
            if col not in _LR_RAW_CYCLICAL_COLS:
                df[col] = np.log1p(np.maximum(0.0, df[col].to_numpy(dtype=float)))
        return df

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LogisticRegressionModel":
        X_inact, y_inact = self._filter_inactive(X, y)
        cols = [c for c in X.columns if c not in _LR_EXCLUDED_COLS | set(self.exclude_cols)]
        self.feature_names_ = cols if cols else list(X.columns)
        self.calibrator_ = None
        self.pipeline_.fit(self._prepare_design_matrix(X_inact), y_inact)
        return self

    def fit_and_calibrate(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        refit_on_val: bool = True,
    ) -> "LogisticRegressionModel":
        X_tr0, y_tr0 = self._filter_inactive(X_train, y_train)
        X_va0, y_va0 = self._filter_inactive(X_val, y_val)

        cols = [c for c in X_train.columns if c not in _LR_EXCLUDED_COLS | set(self.exclude_cols)]
        self.feature_names_ = cols if cols else list(X_train.columns)
        self.pipeline_.fit(self._prepare_design_matrix(X_tr0), y_tr0)

        cal: Optional[RegimeAwareCalibrator] = None
        if "kyiv_onset_rate_14d" in X_tr0.columns and "kyiv_onset_rate_14d" in X_va0.columns and len(X_va0) >= 20:
            raw_tr = self.pipeline_.predict_proba(self._prepare_design_matrix(X_tr0))[:, 1]
            raw_va = self.pipeline_.predict_proba(self._prepare_design_matrix(X_va0))[:, 1]
            cal = RegimeAwareCalibrator()
            cal.tune(
                raw_tr,
                X_tr0["kyiv_onset_rate_14d"].to_numpy(),
                raw_va,
                X_va0["kyiv_onset_rate_14d"].to_numpy(),
                y_va0.to_numpy(),
            )

        if refit_on_val and len(X_va0) > 0 and not X_train.index.equals(X_val.index):
            X_full0 = pd.concat([X_tr0, X_va0])
            y_full0 = pd.concat([y_tr0, y_va0])
            self.pipeline_.fit(self._prepare_design_matrix(X_full0), y_full0)
            if cal is not None and "kyiv_onset_rate_14d" in X_full0.columns:
                raw_full = self.pipeline_.predict_proba(self._prepare_design_matrix(X_full0))[:, 1]
                cal.fit_expectation(raw_full, X_full0["kyiv_onset_rate_14d"].to_numpy())

        self.calibrator_ = cal
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._predict(X, calibrated=True)

    def predict_proba_raw(self, X: pd.DataFrame) -> np.ndarray:
        """Score before the 14-day calibration (shown next to the final number)."""
        return self._predict(X, calibrated=False)

    def _predict(self, X: pd.DataFrame, calibrated: bool) -> np.ndarray:
        out = np.ones(len(X), dtype=float)
        if "kyiv_is_active_at_T" in X.columns:
            inactive = X["kyiv_is_active_at_T"].to_numpy() == 0.0
        else:
            inactive = np.ones(len(X), dtype=bool)

        if np.any(inactive):
            X_in = X.loc[inactive]
            probs = self.pipeline_.predict_proba(self._prepare_design_matrix(X_in))[:, 1]
            if calibrated and self.calibrator_ is not None and "kyiv_onset_rate_14d" in X_in.columns:
                probs = self.calibrator_.predict(probs, X_in["kyiv_onset_rate_14d"].to_numpy())
            out[inactive] = probs

        return np.clip(out, 1e-6, 1.0 - 1e-6)


_CONT_LR_EXCLUDED_COLS = {
    "kyiv_is_active_at_T",
    "kyiv_last_alert_dur_decay",
    "kyiv_hours_since_last_end",
    "kyiv_onset_rate_14d",
    "hour_of_day_kyiv",
    "day_of_week_kyiv",
}


class ContinuationLogisticModel:
    """L2 logistic regression for P(alert still active at T+1h | active at T) on log1p features."""

    def __init__(self, C: float = 0.2, random_state: int = 42, exclude_cols: Optional[List[str]] = None):
        self.C = C
        self.random_state = random_state
        self.exclude_cols = list(exclude_cols or [])
        self.feature_names_: List[str] = []
        self.pipeline_ = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=C, max_iter=1000, random_state=random_state)),
            ]
        )

    def _design(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[self.feature_names_].copy()
        for col in self.feature_names_:
            if col not in _LR_RAW_CYCLICAL_COLS:
                df[col] = np.log1p(np.maximum(0.0, df[col].to_numpy(dtype=float)))
        return df

    def fit(self, X: pd.DataFrame, y_cont: pd.Series) -> "ContinuationLogisticModel":
        """Fit on active-at-T rows only (all rows when the activity flag is absent)."""
        if "kyiv_is_active_at_T" in X.columns:
            mask = (X["kyiv_is_active_at_T"] == 1).to_numpy()
            X, y_cont = X.loc[mask], y_cont.loc[mask]
        excluded = _CONT_LR_EXCLUDED_COLS | set(self.exclude_cols)
        self.feature_names_ = [c for c in X.columns if c not in excluded]
        self.pipeline_.fit(self._design(X), y_cont)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = self.pipeline_.predict_proba(self._design(X))[:, 1]
        return np.clip(probs, 1e-6, 1.0 - 1e-6)


class DurationTableBaseline:
    """P(still active at T+1h) looked up by how long the alert has already lasted.

    Eight duration bins over the trailing year, smoothed toward the overall rate. No ML: a
    continuation model has to beat this table, not only the plain 14-day rate.
    """

    BINS = (-1.0, 15.0, 30.0, 45.0, 60.0, 90.0, 120.0, 180.0, np.inf)
    HISTORY = pd.Timedelta(days=365)
    SMOOTH_HOURS = 10.0

    def __init__(self) -> None:
        self.rates_: np.ndarray = np.full(len(self.BINS) - 1, 0.5)

    def _bin(self, X: pd.DataFrame) -> np.ndarray:
        dur = X["kyiv_active_duration_min_at_T"].to_numpy(dtype=float)
        return np.clip(np.searchsorted(self.BINS, dur, side="left") - 1, 0, len(self.rates_) - 1)

    def fit(self, X: pd.DataFrame, y_cont: pd.Series) -> "DurationTableBaseline":
        mask = ((X["kyiv_is_active_at_T"] == 1) & (X.index >= X.index.max() - self.HISTORY)).to_numpy()
        if not mask.any():
            return self
        y = y_cont.to_numpy(dtype=float)[mask]
        bins = self._bin(X.loc[mask])
        n = np.bincount(bins, minlength=len(self.rates_))
        hits = np.bincount(bins, weights=y, minlength=len(self.rates_))
        self.rates_ = (hits + self.SMOOTH_HOURS * y.mean()) / (n + self.SMOOTH_HOURS)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.rates_[self._bin(X)]
