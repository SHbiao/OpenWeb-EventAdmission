"""Offline exact-budget routing, online frozen-threshold routing, and budget-drift calculations."""
from __future__ import annotations

import numpy as np
from scipy.special import expit


def binary_entropy(scores: np.ndarray) -> np.ndarray:
    """Binary Shannon entropy of logistic-transformed scalar scores."""
    p = np.clip(expit(np.asarray(scores, dtype=np.float64)), 1e-12, 1.0 - 1e-12)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def compute_ood_priority_offset(cal_scores: np.ndarray, margin_pad: float = 110.0) -> float:
    """Compute and freeze the OOD-aware Score tier offset strictly from DEV Cal scores.

    Using a single DEV Cal constant guarantees item-by-item online execution with zero
    test-cohort batch or order dependence.
    """
    arr = np.asarray(cal_scores, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("cal_scores must be non-empty")
    return float(np.max(arr) - np.min(arr) + float(margin_pad))


def routing_priority(
    strategy: str,
    s_bge: np.ndarray,
    ood_dist: np.ndarray,
    tau_bge: float,
    ood_tau: float,
    ood_priority_offset: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Compute item-independent escalation priority scores (higher = escalate first)."""
    s = np.asarray(s_bge, dtype=np.float64)
    d = np.asarray(ood_dist, dtype=np.float64)
    if strategy == "Random":
        if rng is None:
            raise ValueError("Random strategy requires an explicit numpy Generator.")
        return rng.random(len(s))
    if strategy == "High-score":
        return s.copy()
    if strategy == "Margin":
        return -np.abs(s - float(tau_bge))
    if strategy == "Entropy":
        return binary_entropy(s)
    if strategy == "OOD":
        return d.copy()
    if strategy == "OOD-aware Score":
        if ood_priority_offset is None or not np.isfinite(ood_priority_offset):
            raise ValueError(
                "OOD-aware Score requires a finite frozen DEV Cal ood_priority_offset "
                "(test-cohort max-min scaling is prohibited)."
            )
        ood_flag = (d > float(ood_tau)).astype(np.float64)
        return ood_flag * float(ood_priority_offset) + s
    raise ValueError(f"Unknown routing strategy: {strategy}")


def select_exact_budget_mask(priority: np.ndarray, target_budget: float) -> np.ndarray:
    """Protocol A: Select exactly K = round(b * N) top-priority items (stable mergesort tie-break)."""
    n = len(priority)
    k = int(round(float(target_budget) * n))
    mask = np.zeros(n, dtype=bool)
    if k <= 0:
        return mask
    if k >= n:
        mask[:] = True
        return mask
    mask[np.argsort(-np.asarray(priority, dtype=np.float64), kind="mergesort")[:k]] = True
    return mask


def compute_online_quantile_cutoff(cal_priority: np.ndarray, target_budget: float) -> float:
    """Protocol B: Frozen DEV Cal (1 - b) quantile threshold applied item-by-item online."""
    b = float(target_budget)
    if b <= 0.0:
        return float("inf")
    if b >= 1.0:
        return float("-inf")
    return float(np.quantile(np.asarray(cal_priority, dtype=np.float64), 1.0 - b))


def apply_online_threshold_routing(
    cal_priority: np.ndarray,
    test_priority: np.ndarray,
    target_budget: float,
) -> tuple[np.ndarray, float, float]:
    """Apply frozen DEV Cal quantile threshold online and return (mask, actual_rate, drift)."""
    thr = compute_online_quantile_cutoff(cal_priority, target_budget)
    tp = np.asarray(test_priority, dtype=np.float64)
    if np.isfinite(thr):
        mask = tp >= thr
    else:
        mask = np.ones(len(tp), dtype=bool) if thr < 0 else np.zeros(len(tp), dtype=bool)
    actual_rate = float(np.mean(mask))
    drift = actual_rate - float(target_budget)
    return mask, actual_rate, drift


def apply_online_random_routing(
    n_items: int,
    target_budget: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float]:
    """Protocol B online Random baseline: independent per-item Bernoulli(target_budget) sampling."""
    b = float(target_budget)
    mask = rng.random(int(n_items)) < b
    actual_rate = float(np.mean(mask))
    drift = actual_rate - b
    return mask, actual_rate, drift


def combine_cascade_decisions(
    escalation_mask: np.ndarray,
    tier0_pred: np.ndarray,
    tier1_pred: np.ndarray,
    mechanism: str = "two_way_local_decision",
) -> np.ndarray:
    """Combine local and escalated predictions under one-way early rejection or two-way local decision."""
    mask = np.asarray(escalation_mask, dtype=bool)
    t1 = np.asarray(tier1_pred, dtype=np.int8)
    if mechanism == "one_way_early_reject":
        t0 = np.zeros_like(t1, dtype=np.int8)
    elif mechanism == "two_way_local_decision":
        t0 = np.asarray(tier0_pred, dtype=np.int8)
    else:
        raise ValueError(f"Unknown routing mechanism: {mechanism}")
    return np.where(mask, t1, t0).astype(np.int8)
