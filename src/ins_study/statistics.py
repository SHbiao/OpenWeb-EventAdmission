"""Empirical paired bootstrap inference, plus-one finite-resampling sensitivity, and exact Holm step-down."""
from __future__ import annotations

from typing import Any

import numpy as np


def holm_step_down(pvals: list[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down adjustment on unrounded p-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals, kind="mergesort")
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def summarize_paired_bootstrap_diffs(diffs: np.ndarray, point_diff: float) -> dict[str, Any]:
    """Summarize bootstrap differences, omitting non-finite (e.g., zero-positive) draws cleanly.

    Reports both:
      - empirical two-sided tail proportion: min(1, 2 * n_min / B_eff)
      - plus-one finite-resampling sensitivity: min(1, 2 * (n_min + 1) / (B_eff + 1))
    """
    arr = np.asarray(diffs, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    b_eff = int(len(valid))
    if b_eff == 0:
        raise ValueError("Zero finite bootstrap resamples available")
    n_le = int(np.sum(valid <= 0.0))
    n_ge = int(np.sum(valid >= 0.0))
    n_eq = int(np.sum(valid == 0.0))
    n_min = min(n_le, n_ge)
    p_emp = min(1.0, 2.0 * n_min / b_eff)
    p_sens = min(1.0, 2.0 * (n_min + 1.0) / (b_eff + 1.0))
    lo, hi = float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))
    return {
        "delta": float(point_diff),
        "ci_lo": lo,
        "ci_hi": hi,
        "B_eff": b_eff,
        "n_le_zero": n_le,
        "n_ge_zero": n_ge,
        "n_eq_zero": n_eq,
        "n_min_tail": n_min,
        "p_raw_empirical": p_emp,
        "p_raw_sensitivity": p_sens,
    }


def paired_f1_bootstrap_with_zero_pos_guard(
    y_true: np.ndarray,
    weight_matrix: np.ndarray,
    preds_a: list[np.ndarray],
    preds_b: list[np.ndarray],
) -> dict[str, Any]:
    """Compute paired F1 bootstrap excluding draws with zero positives (tracking B_eff explicitly)."""
    y = np.asarray(y_true, dtype=np.int8)
    W = np.asarray(weight_matrix, dtype=np.float64)
    n_pos = W @ (y == 1).astype(np.float64)

    def _agg(plist: list[np.ndarray]) -> np.ndarray:
        s = np.zeros(W.shape[0], dtype=np.float64)
        for p in plist:
            pa = np.asarray(p, dtype=np.int8)
            tp = W @ ((pa == 1) & (y == 1)).astype(np.float64)
            fp = W @ ((pa == 1) & (y == 0)).astype(np.float64)
            fn = W @ ((pa == 0) & (y == 1)).astype(np.float64)
            den = 2.0 * tp + fp + fn
            s += np.where(n_pos > 0, np.where(den > 0, 2.0 * tp / np.maximum(den, 1.0), 0.0), np.nan)
        return s / float(len(plist))

    def _pt(plist: list[np.ndarray]) -> float:
        vals = []
        for p in plist:
            pa = np.asarray(p, dtype=np.int8)
            tp = int(np.sum((pa == 1) & (y == 1)))
            fp = int(np.sum((pa == 1) & (y == 0)))
            fn = int(np.sum((pa == 0) & (y == 1)))
            vals.append((2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0)
        return float(np.mean(vals))

    return summarize_paired_bootstrap_diffs(_agg(preds_a) - _agg(preds_b), _pt(preds_a) - _pt(preds_b))
