"""Skill of a forecast against a reference, with honest uncertainty.

Why not just the mean of per-window scores: a quiet window with 30 active hours would
count as much as a busy one with 170. Here every forecast hour has the same weight
(pooled), and the interval comes from resampling whole weeks, because neighboring hours
are not independent.
"""

from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd

BOOTSTRAP_ROUNDS = 5000


def pooled_skill(
    y: pd.Series,
    p: pd.Series,
    p_ref: pd.Series,
    rounds: int = BOOTSTRAP_ROUNDS,
    seed: int = 0,
) -> Dict[str, Any]:
    """Brier skill score 1 - sum((p-y)^2) / sum((p_ref-y)^2) with a 95% weekly block bootstrap interval."""
    err = (p - y) ** 2
    err_ref = (p_ref - y) ** 2
    out: Dict[str, Any] = {"n_hours": int(len(y)), "bss": None, "ci95": None, "proven": False}
    if len(y) == 0 or err_ref.sum() == 0:
        return out
    out["bss"] = round(float(1.0 - err.sum() / err_ref.sum()), 4)

    week = (y.index - y.index.min()) // pd.Timedelta(days=7)
    e = err.groupby(week).sum().to_numpy()
    r = err_ref.groupby(week).sum().to_numpy()
    if len(e) < 4:  # too few blocks for an interval
        return out
    idx = np.random.default_rng(seed).integers(0, len(e), size=(rounds, len(e)))
    denom = r[idx].sum(axis=1)
    bss = 1.0 - e[idx].sum(axis=1)[denom > 0] / denom[denom > 0]
    lo, hi = np.quantile(bss, [0.025, 0.975])
    out["ci95"] = [round(float(lo), 4), round(float(hi), 4)]
    out["proven"] = bool(lo > 0)
    return out


def skill_table(
    frame: pd.DataFrame,
    models: Iterable[str],
    target: str,
    reference: str,
    latest_windows: int = 4,
    rounds: int = BOOTSTRAP_ROUNDS,
) -> Dict[str, Any]:
    """Pooled skill of each model over all windows and over the latest ones (window 0 = newest)."""
    parts: Dict[str, Optional[pd.DataFrame]] = {
        "all_windows": frame,
        f"latest_{latest_windows}_windows": frame[frame["window"] < latest_windows],
    }
    return {
        name: {
            part: pooled_skill(f[target], f[name], f[reference], rounds=rounds)
            for part, f in parts.items()
        }
        for name in models
        if name != reference
    }
