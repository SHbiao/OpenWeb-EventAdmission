"""Operating-point calibration: Nominal empirical FPR control and Clopper-Pearson finite-sample control."""
from __future__ import annotations

import math
from typing import Dict
import numpy as np
from scipy.stats import beta as sp_beta


def clopper_pearson_upper(k: int, n: int, delta: float = 0.15) -> float:
    """One-sided Clopper-Pearson (1 - delta) upper confidence bound for Binomial(k, n)."""
    if n <= 0 or k >= n:
        return 1.0
    return float(sp_beta.ppf(1.0 - delta, k + 1, n - k))


def max_fp_clopper_pearson(n_neg: int, alpha: float = 0.20, delta: float = 0.15) -> int:
    """Largest integer k such that Clopper-Pearson upper(k, n_neg, delta) <= alpha."""
    best = -1
    for k in range(n_neg + 1):
        if clopper_pearson_upper(k, n_neg, delta=delta) <= alpha:
            best = k
    return best


def _select_threshold_with_fp_cap(scores: np.ndarray, y: np.ndarray, max_fp: int) -> Dict:
    """Select threshold maximizing (cal_TP, -cal_FP, threshold) subject to cal_FP <= max_fp."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.int8)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    finite_vals = np.unique(scores[np.isfinite(scores)])
    candidates = list(finite_vals) + [math.inf]

    best_key = None
    best_res = {
        "threshold": math.inf,
        "cal_TP": 0,
        "cal_FP": 0,
        "cal_FPR": 0.0,
        "cal_Retention": 0.0,
    }
    for thr in candidates:
        pred = np.zeros(len(scores), dtype=np.int8) if math.isinf(thr) else (np.isfinite(scores) & (scores >= thr)).astype(np.int8)
        fp = int(np.sum((pred == 1) & (y == 0)))
        if fp > max_fp:
            continue
        tp = int(np.sum((pred == 1) & (y == 1)))
        key = (tp, -fp, float(thr))
        if best_key is None or key > best_key:
            best_key = key
            best_res = {
                "threshold": float(thr),
                "cal_TP": tp,
                "cal_FP": fp,
                "cal_FPR": (fp / n_neg) if n_neg > 0 else 0.0,
                "cal_Retention": (tp / n_pos) if n_pos > 0 else 0.0,
            }
    return best_res


def select_nominal_threshold(scores: np.ndarray, y: np.ndarray, alpha: float = 0.20) -> Dict:
    """Nominal empirical calibration: empirical FPR <= alpha on DEV Cal (max_fp = 23 for n_neg = 118)."""
    n_neg = int(np.sum(np.asarray(y) == 0))
    max_fp = int(math.floor(alpha * n_neg + 1e-12))
    return _select_threshold_with_fp_cap(scores, y, max_fp=max_fp)


def select_cp_threshold(scores: np.ndarray, y: np.ndarray, alpha: float = 0.20, delta: float = 0.15) -> Dict:
    """Clopper-Pearson conservative finite-sample calibration on DEV Cal (max_fp = 18 for n_neg = 118)."""
    n_neg = int(np.sum(np.asarray(y) == 0))
    max_fp = max_fp_clopper_pearson(n_neg=n_neg, alpha=alpha, delta=delta)
    if max_fp < 0:
        return {"threshold": math.inf, "cal_TP": 0, "cal_FP": 0, "cal_FPR": 0.0, "cal_Retention": 0.0}
    return _select_threshold_with_fp_cap(scores, y, max_fp=max_fp)


def apply_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Apply frozen decision threshold; non-finite scores are rejected (fail-closed)."""
    scores = np.asarray(scores, dtype=np.float64)
    if math.isinf(threshold):
        return np.zeros(len(scores), dtype=np.int8)
    return (np.isfinite(scores) & (scores >= threshold)).astype(np.int8)
