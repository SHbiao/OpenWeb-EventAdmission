"""Pairwise error complementarity (Fix/Break/Net/Jaccard), recorded-route replay, and CP Pareto frontier."""
from __future__ import annotations

from typing import Any

import numpy as np

from src.evaluation.metrics import compute_complete_stream_metrics


def compute_error_complementarity(y_true: np.ndarray, cheap_pred: np.ndarray, exp_pred: np.ndarray) -> dict[str, float]:
    """Compute Both Correct, Both Wrong, Fix, Break, Net Correction, and Error Jaccard."""
    y = np.asarray(y_true, dtype=np.int8)
    c_ok = np.asarray(cheap_pred, dtype=np.int8) == y
    e_ok = np.asarray(exp_pred, dtype=np.int8) == y

    both_correct = int(np.sum(c_ok & e_ok))
    both_wrong = int(np.sum((~c_ok) & (~e_ok)))
    fix = int(np.sum((~c_ok) & e_ok))
    brk = int(np.sum(c_ok & (~e_ok)))
    err_union = int(np.sum((~c_ok) | (~e_ok)))
    jaccard = (both_wrong / err_union) if err_union > 0 else 0.0

    return {
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "fix": fix,
        "break": brk,
        "net_correction": fix - brk,
        "error_jaccard": float(jaccard),
    }


def replay_recorded_execution_route(
    y_true: np.ndarray,
    recorded_mask: np.ndarray,
    tier0_pred: np.ndarray,
    fused_tier1_pred: np.ndarray,
) -> dict[str, Any]:
    """Reconstruct complete-stream performance from frozen predictions along a recorded GPU execution mask."""
    mask = np.asarray(recorded_mask, dtype=bool)
    pred = np.where(mask, np.asarray(fused_tier1_pred, dtype=np.int8), np.asarray(tier0_pred, dtype=np.int8))
    met = compute_complete_stream_metrics(y_true=y_true, y_pred=pred, scores=None)
    met["actual_esc_rate"] = float(np.mean(mask))
    met["esc_count"] = int(np.sum(mask))
    return met


def identify_cp_pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Identify non-dominated points (lower mean_ms, higher F1) strictly among CP-eligible systems."""
    cp_pts = [p for p in points if int(p.get("eligible_for_cp_pareto", 1)) == 1]
    out = []
    for pi in points:
        rec = dict(pi)
        if int(pi.get("eligible_for_cp_pareto", 1)) != 1:
            rec["on_cp_pareto_frontier"] = 0
            out.append(rec)
            continue
        dominated = any(
            (pj is not pi)
            and float(pj["mean_ms"]) <= float(pi["mean_ms"])
            and float(pj["F1"]) >= float(pi["F1"])
            and (float(pj["mean_ms"]) < float(pi["mean_ms"]) or float(pj["F1"]) > float(pi["F1"]))
            for pj in cp_pts
        )
        rec["on_cp_pareto_frontier"] = int(not dominated)
        out.append(rec)
    return out
