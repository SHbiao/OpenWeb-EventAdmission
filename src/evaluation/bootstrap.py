"""Stratified paired document bootstrap (Core) and cluster bootstrap (External).

Matches the formal experimental evaluation protocol:
  - Core (Eval, Temporal): platform x source stratified paired document bootstrap (B=10,000, seed=20260928).
  - External (CrisisLexT26, RumourEval Reddit): cluster bootstrap over 26 crises / 65 threads (B=10,000, seed=20260928).
  - Shared document indices across all 6 backbones (macro-averaged per resample; never treated as 6x samples).
  - Fail-closed complete-stream AUROC (unscored inputs ranked lowest at -1e30; never dropped or crashing on NaN).
  - Explicit tracking of zero-positive and zero-negative draws without imputing undefined metrics.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .metrics import compute_complete_stream_metrics, fast_auroc


def make_stratified_draws(
    y: np.ndarray,
    strata: Sequence[str],
    n_boot: int = 10000,
    seed: int = 20260928,
) -> Tuple[List[np.ndarray], int, int]:
    """Generate platform x source stratified paired document bootstrap indices."""
    rng = np.random.default_rng(seed)
    by_st: Dict[str, List[int]] = {}
    for idx, st in enumerate(strata):
        by_st.setdefault(str(st), []).append(idx)
    st_arrays = [np.array(v, dtype=np.int64) for _, v in sorted(by_st.items())]

    draws: List[np.ndarray] = []
    zero_pos = 0
    zero_neg = 0
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(arr, size=len(arr), replace=True) for arr in st_arrays])
        yb = y[idx]
        if int((yb == 1).sum()) == 0:
            zero_pos += 1
        if int((yb == 0).sum()) == 0:
            zero_neg += 1
        draws.append(idx)
    return draws, zero_pos, zero_neg


def make_cluster_draws(
    clusters: Sequence[str],
    n_boot: int = 10000,
    seed: int = 20260928,
) -> Tuple[List[np.ndarray], int]:
    """Generate cluster bootstrap indices resampling whole crises or threads with replacement."""
    rng = np.random.default_rng(seed)
    cl_to_idx: Dict[str, List[int]] = defaultdict(list)
    for i, c in enumerate(clusters):
        cl_to_idx[str(c)].append(i)
    cl_arrays = [np.array(cl_to_idx[c], dtype=np.int64) for c in sorted(cl_to_idx.keys())]
    n_clusters = len(cl_arrays)
    draws = [np.concatenate([cl_arrays[c] for c in rng.integers(0, n_clusters, size=n_clusters)]) for _ in range(n_boot)]
    return draws, n_clusters


def paired_macro_bootstrap(
    y_true: np.ndarray,
    draws: List[np.ndarray],
    left_preds_list: List[np.ndarray],
    left_scores_list: Optional[List[np.ndarray]],
    right_preds_list: List[np.ndarray],
    right_scores_list: Optional[List[np.ndarray]],
) -> Dict[str, Any]:
    """Paired bootstrap sharing identical resampled indices across M backbones (M=1 or M=6)."""
    y = np.asarray(y_true, dtype=np.int8)
    M = len(left_preds_list)
    if len(right_preds_list) != M:
        raise ValueError(f"Mismatched backbone list length: {M} vs {len(right_preds_list)}")

    have_scores = (left_scores_list is not None) and (right_scores_list is not None)
    d_ret: List[float] = []
    d_fpr: List[float] = []
    d_f1: List[float] = []
    d_auc: List[float] = []
    zero_pos_draws = 0
    zero_neg_draws = 0

    for idx in draws:
        yb = y[idx]
        npos = int((yb == 1).sum())
        nneg = len(yb) - npos
        if npos == 0:
            zero_pos_draws += 1
        if nneg == 0:
            zero_neg_draws += 1

        if nneg > 0:
            fp_l = sum(int(((yb == 0) & (left_preds_list[m][idx] == 1)).sum()) / nneg for m in range(M)) / M
            fp_r = sum(int(((yb == 0) & (right_preds_list[m][idx] == 1)).sum()) / nneg for m in range(M)) / M
            d_fpr.append(fp_l - fp_r)

        if npos > 0:
            r_l = r_r = f1_l = f1_r = 0.0
            for m in range(M):
                lp = left_preds_list[m][idx]
                rp = right_preds_list[m][idx]
                tpl = int(((yb == 1) & (lp == 1)).sum())
                fpl = int(((yb == 0) & (lp == 1)).sum())
                tpr = int(((yb == 1) & (rp == 1)).sum())
                fpr_ = int(((yb == 0) & (rp == 1)).sum())
                r_l += tpl / npos
                r_r += tpr / npos
                dl = 2 * tpl + fpl + (npos - tpl)
                dr = 2 * tpr + fpr_ + (npos - tpr)
                f1_l += (2.0 * tpl / dl) if dl > 0 else 0.0
                f1_r += (2.0 * tpr / dr) if dr > 0 else 0.0
            d_ret.append((r_l - r_r) / M)
            d_f1.append((f1_l - f1_r) / M)

        if have_scores and npos > 0 and nneg > 0:
            al = sum(fast_auroc(yb, left_scores_list[m][idx]) for m in range(M)) / M
            ar = sum(fast_auroc(yb, right_scores_list[m][idx]) for m in range(M)) / M
            d_auc.append(al - ar)

    def _ci(arr: List[float]) -> Tuple[Optional[float], Optional[float]]:
        if not arr:
            return None, None
        a = np.asarray(arr, dtype=np.float64)
        return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

    ml = [
        compute_complete_stream_metrics(y, left_preds_list[m], left_scores_list[m] if have_scores else None)
        for m in range(M)
    ]
    mr = [
        compute_complete_stream_metrics(y, right_preds_list[m], right_scores_list[m] if have_scores else None)
        for m in range(M)
    ]

    def _pt_diff(key: str) -> Optional[float]:
        vals = [a[key] - b[key] for a, b in zip(ml, mr) if a[key] is not None and b[key] is not None]
        return float(np.mean(vals)) if len(vals) == M else None

    ret_lo, ret_hi = _ci(d_ret)
    fpr_lo, fpr_hi = _ci(d_fpr)
    f1_lo, f1_hi = _ci(d_f1)
    auc_lo, auc_hi = _ci(d_auc)

    return {
        "total_B": len(draws),
        "zero_pos_draws": zero_pos_draws,
        "zero_neg_draws": zero_neg_draws,
        "valid_B_Ret": len(d_ret),
        "valid_B_FPR": len(d_fpr),
        "valid_B_F1": len(d_f1),
        "valid_B_AUROC": len(d_auc),
        "delta_Retention": _pt_diff("Retention"),
        "ci_Retention": [ret_lo, ret_hi] if ret_lo is not None else None,
        "delta_FPR": _pt_diff("FPR"),
        "ci_FPR": [fpr_lo, fpr_hi] if fpr_lo is not None else None,
        "delta_F1": _pt_diff("F1"),
        "ci_F1": [f1_lo, f1_hi] if f1_lo is not None else None,
        "delta_AUROC": _pt_diff("AUROC") if have_scores else None,
        "ci_AUROC": [auc_lo, auc_hi] if auc_lo is not None else None,
    }
