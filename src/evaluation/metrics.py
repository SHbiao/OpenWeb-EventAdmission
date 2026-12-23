"""Complete-stream event admission evaluation metrics and failure-state diagnostics.

Strictly distinguishes:
  1. Raw score availability (overall, positive, and negative score coverage).
  2. Binary admission decisions (TP, FP, TN, FN, Retention, FPR, Precision, F1).
  3. Complete-stream fail-closed ranking representation (unscored items tied strictly below finite scores).
  4. Binary-only policies without continuous scores (coverage/ranking fields reported as None, never 1.0).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_curve


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats and numpy scalars to RFC-8259 compliant JSON types."""
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def fast_auroc(y_true: np.ndarray, scores: np.ndarray) -> Optional[float]:
    """Complete-stream AUROC with unscored (non-finite) inputs ranked strictly lowest (-1e30 tie)."""
    y = np.asarray(y_true, dtype=np.int8)
    sc = np.asarray(scores, dtype=np.float64)
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    s_full = np.where(np.isfinite(sc), sc, -1e30)
    ranks = rankdata(s_full)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_pauc_std(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.20) -> Optional[float]:
    """McClish standardized partial AUC on FPR in [0, max_fpr] (0.5=random, 1.0=perfect)."""
    y = np.asarray(y_true, dtype=np.int8)
    sc = np.asarray(scores, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return None
    s_full = np.where(np.isfinite(sc), sc, -1e30)
    fpr, tpr, _ = roc_curve(y, s_full)
    stop = int(np.searchsorted(fpr, max_fpr, side="right"))
    fpr_c = list(fpr[:stop])
    tpr_c = list(tpr[:stop])
    if fpr_c[-1] < max_fpr and stop < len(fpr):
        x0, x1 = float(fpr[stop - 1]), float(fpr[stop])
        y0, y1 = float(tpr[stop - 1]), float(tpr[stop])
        interp_y = y0 + (y1 - y0) * (max_fpr - x0) / max(x1 - x0, 1e-12)
        fpr_c.append(max_fpr)
        tpr_c.append(interp_y)
    trap = getattr(np, "trapezoid", None) or np.trapz
    raw = float(trap(tpr_c, fpr_c))
    min_area = 0.5 * max_fpr * max_fpr
    max_area = max_fpr
    return float(0.5 * (1.0 + (raw - min_area) / (max_area - min_area)))


def compute_complete_stream_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: Optional[np.ndarray] = None,
    policy_type: str = "fail_closed",
    max_fpr_pauc: float = 0.20,
) -> Dict[str, Any]:
    """Compute complete-stream operating-point, score-availability, loss-decomposition, and ranking metrics.

    Args:
        y_true: Binary gold labels (0/1), length N.
        y_pred: Binary admission decisions (0/1), length N.
        scores: Optional continuous scores (NaN/Inf = unscored). Pass None for binary-only policies.
        policy_type: One of 'fail_closed' (default), 'fallback', 'fail_open', or 'binary_only'.
        max_fpr_pauc: FPR ceiling for standardized partial AUC (default 0.20).
    """
    y = np.asarray(y_true, dtype=np.int8)
    pred = np.asarray(y_pred, dtype=np.int8)
    if len(y) != len(pred):
        raise ValueError(f"Length mismatch: y_true={len(y)} vs y_pred={len(pred)}")

    n = int(len(y))
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    n_pos = tp + fn
    n_neg = tn + fp

    retention = (tp / n_pos) if n_pos > 0 else None
    fpr = (fp / n_neg) if n_neg > 0 else None
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    accuracy = ((tp + tn) / n) if n > 0 else None
    filter_rate = ((tn + fn) / n) if n > 0 else None

    out: Dict[str, Any] = {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "total_missed_positives": fn,
        "Retention": retention,
        "FPR": fpr,
        "Precision": precision,
        "F1": f1,
        "Accuracy": accuracy,
        "Filter_Rate": filter_rate,
        "policy_type": "binary_only" if scores is None else policy_type,
        "n_scored": None,
        "overall_score_coverage": None,
        "n_pos_scored": None,
        "positive_score_coverage": None,
        "n_neg_scored": None,
        "negative_score_coverage": None,
        "upstream_pos_loss_count": None,
        "upstream_pos_loss_rate": None,
        "decision_pos_loss_count": None,
        "decision_pos_loss_rate": None,
        "loss_identity_verified": None,
        "AUROC": None,
        "PR_AUC": None,
        "pAUC_std": None,
    }

    if scores is not None:
        sc = np.asarray(scores, dtype=np.float64)
        if len(sc) != n:
            raise ValueError(f"Length mismatch: scores={len(sc)} vs y_true={n}")
        fin = np.isfinite(sc)
        n_scored = int(np.sum(fin))
        n_pos_scored = int(np.sum(fin & (y == 1)))
        n_neg_scored = int(np.sum(fin & (y == 0)))

        out["n_scored"] = n_scored
        out["overall_score_coverage"] = (n_scored / n) if n > 0 else None
        out["n_pos_scored"] = n_pos_scored
        out["positive_score_coverage"] = (n_pos_scored / n_pos) if n_pos > 0 else None
        out["n_neg_scored"] = n_neg_scored
        out["negative_score_coverage"] = (n_neg_scored / n_neg) if n_neg > 0 else None

        unscored_pos_missed = int(np.sum((~fin) & (y == 1) & (pred == 0)))
        scored_pos_missed = int(np.sum(fin & (y == 1) & (pred == 0)))

        if policy_type == "fail_closed":
            unscored_pos_admitted = int(np.sum((~fin) & (y == 1) & (pred == 1)))
            if unscored_pos_admitted != 0:
                raise ValueError(
                    f"Fail-closed invariant violated: {unscored_pos_admitted} unscored positives were admitted."
                )
            out["upstream_pos_loss_count"] = unscored_pos_missed
            out["upstream_pos_loss_rate"] = (unscored_pos_missed / n_pos) if n_pos > 0 else None
            out["decision_pos_loss_count"] = scored_pos_missed
            out["decision_pos_loss_rate"] = (scored_pos_missed / n_pos) if n_pos > 0 else None
            identity_ok = (unscored_pos_missed + scored_pos_missed) == fn
            if not identity_ok:
                raise AssertionError(
                    f"Loss decomposition identity failed: {unscored_pos_missed} + {scored_pos_missed} != {fn}"
                )
            out["loss_identity_verified"] = True
        else:
            # Non-fail-closed policies (e.g., fallback or fail-open) may recover unscored items via another stage
            out["upstream_pos_loss_count"] = unscored_pos_missed
            out["upstream_pos_loss_rate"] = (unscored_pos_missed / n_pos) if n_pos > 0 else None
            out["decision_pos_loss_count"] = scored_pos_missed
            out["decision_pos_loss_rate"] = (scored_pos_missed / n_pos) if n_pos > 0 else None
            out["loss_identity_verified"] = (unscored_pos_missed + scored_pos_missed) == fn

        if n_pos > 0 and n_neg > 0 and n_scored > 0:
            out["AUROC"] = fast_auroc(y, sc)
            floor_ap = float(np.nanmin(sc[fin])) - 10.0
            s_ap = np.where(fin, sc, floor_ap)
            out["PR_AUC"] = float(average_precision_score(y, s_ap))
            out["pAUC_std"] = compute_pauc_std(y, sc, max_fpr=max_fpr_pauc)

    return out


def compute_failure_state_summary(y_true: np.ndarray, ext_states: np.ndarray) -> List[Dict[str, Any]]:
    """Summarize item counts, positive counts, and conditional positive rates across extraction states."""
    y = np.asarray(y_true, dtype=np.int8)
    st = np.asarray(ext_states)
    n = len(y)
    rows: List[Dict[str, Any]] = []
    for state_name in ("VALID_SCORE", "VALID_EMPTY", "TECH_FAILURE"):
        mask = st == state_name
        cnt = int(np.sum(mask))
        pos = int(np.sum(y[mask] == 1))
        rows.append({
            "state": state_name,
            "count": cnt,
            "share": (cnt / n) if n > 0 else None,
            "positives": pos,
            "conditional_pos_rate": (pos / cnt) if cnt > 0 else None,
        })
    return rows
