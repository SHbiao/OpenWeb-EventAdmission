#!/usr/bin/env python3
"""Evaluate complete-stream event admission predictions with strict calibration checking
and formal stratified (core) or cluster (external) paired bootstrap comparisons.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.bootstrap import make_cluster_draws, make_stratified_draws, paired_macro_bootstrap
from src.evaluation.metrics import (
    compute_complete_stream_metrics,
    compute_failure_state_summary,
    sanitize_for_json,
)

SHARED_METHODS = {
    "TFIDF_LR",
    "BGE_M3_LR",
    "EVENTX_RoBERTa",
    "EVENTX_T5",
    "EVENTX_RoBERTa_Candidate",
    "EVENTX_T5_Candidate",
}


def resolve_method_arrays(
    data,
    split: str,
    backbone: str,
    method: str,
    calibration: Optional[str],
) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
    """Strictly resolve prediction and score arrays without silently falling back from CP to Nom."""
    is_core = split in ("eval", "temporal")
    mask = None if is_core else (data["datasets"] == split)
    sbb = backbone.replace(".", "_").replace("-", "_")

    if method in SHARED_METHODS:
        prefix = f"{split}__{method}" if is_core else method
        if calibration == "CP":
            raise ValueError(f"Shared method '{method}' does not have a CP calibration variant; use --calibration Nom or omit --calibration.")
        pred_key = f"{prefix}__pred"
        score_key = f"{prefix}__score"
        resolved_cal = "Nom"
    else:
        prefix = f"{split}__{sbb}__{method}" if is_core else f"{sbb}__{method}"
        score_key = f"{prefix}__score"
        avail = []
        if f"{prefix}__Nom_pred" in data.files:
            avail.append("Nom")
        if f"{prefix}__CP_pred" in data.files:
            avail.append("CP")
        if f"{prefix}__pred" in data.files:
            avail.append("Nom")

        if calibration is None:
            if f"{prefix}__Nom_pred" in data.files:
                pred_key, resolved_cal = f"{prefix}__Nom_pred", "Nom"
            elif f"{prefix}__pred" in data.files:
                pred_key, resolved_cal = f"{prefix}__pred", "Nom"
            else:
                raise KeyError(f"No prediction array found for prefix '{prefix}'.")
        elif calibration == "CP":
            pred_key = f"{prefix}__CP_pred"
            if pred_key not in data.files:
                raise ValueError(
                    f"Method '{method}' on '{split}' does not have a CP calibration array (available: {sorted(set(avail))}). "
                    "Refusing to silently fall back to Nominal."
                )
            resolved_cal = "CP"
        elif calibration == "Nom":
            if f"{prefix}__Nom_pred" in data.files:
                pred_key = f"{prefix}__Nom_pred"
            elif f"{prefix}__pred" in data.files:
                pred_key = f"{prefix}__pred"
            else:
                raise KeyError(f"No Nominal prediction array found for '{prefix}'.")
            resolved_cal = "Nom"
        else:
            raise ValueError(f"Unsupported calibration '{calibration}'.")

    preds = data[pred_key] if is_core else data[pred_key][mask]
    scores = (data[score_key] if is_core else data[score_key][mask]) if score_key in data.files else None
    return preds, scores, resolved_cal


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate event admission predictions on complete-stream metrics.")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to prediction .npz file.")
    parser.add_argument("--split", type=str, required=True, choices=["eval", "temporal", "CrisisLexT26", "RumourEval2019_Reddit"])
    parser.add_argument("--backbone", type=str, default="Qwen2.5-7B", help="Backbone name (e.g., Qwen2.5-7B).")
    parser.add_argument("--method", type=str, default="LayerProbe", help="Method name (e.g., Direct, Extraction, State_Fusion, LayerProbe, ConfCascade_Probe).")
    parser.add_argument("--calibration", type=str, default=None, choices=["Nom", "CP"], help="Calibration variant (strictly checked; no silent fallback).")
    parser.add_argument("--compare-to", type=str, default=None, help="Baseline method for formal paired bootstrap.")
    parser.add_argument("--compare-calibration", type=str, default=None, choices=["Nom", "CP"], help="Calibration variant for --compare-to.")
    parser.add_argument("--n-boot", type=int, default=10000, help="Bootstrap resamples when --compare-to is specified (default: 10000).")
    parser.add_argument("--seed", type=int, default=20260928, help="Bootstrap RNG seed.")
    args = parser.parse_args()

    data = np.load(args.predictions, allow_pickle=False)
    is_core = args.split in ("eval", "temporal")
    sbb = args.backbone.replace(".", "_").replace("-", "_")

    if is_core:
        y = data[f"{args.split}__y"]
        strata = data[f"{args.split}__strata"] if f"{args.split}__strata" in data.files else None
        clusters = None
        st_key = f"{args.split}__{sbb}__ext_state"
    else:
        mask = data["datasets"] == args.split
        y = data["y"][mask]
        strata = None
        clusters = data["clusters"][mask]
        st_key = f"{sbb}__ext_state"

    preds, scores, resolved_cal = resolve_method_arrays(data, args.split, args.backbone, args.method, args.calibration)
    ptype = "binary_only" if scores is None else ("fallback" if args.method == "Extract_Fallback" else "fail_closed")
    metrics = compute_complete_stream_metrics(y, preds, scores=scores, policy_type=ptype)

    out = {
        "split": args.split,
        "backbone": args.backbone if args.method not in SHARED_METHODS else "shared",
        "method": args.method,
        "calibration": resolved_cal,
        "metrics": metrics,
    }

    if st_key in data.files:
        st = data[st_key] if is_core else data[st_key][mask]
        out["extraction_failure_states"] = compute_failure_state_summary(y, st)

    if args.compare_to:
        b_preds, b_scores, b_cal = resolve_method_arrays(
            data, args.split, args.backbone, args.compare_to, args.compare_calibration
        )
        if is_core:
            if strata is None:
                raise RuntimeError("Missing platform x source strata array for core stratified bootstrap.")
            draws, _, _ = make_stratified_draws(y, strata, n_boot=args.n_boot, seed=args.seed)
            scheme = "stratified_platform_source_paired"
        else:
            draws, n_cl = make_cluster_draws(clusters, n_boot=args.n_boot, seed=args.seed)
            scheme = f"cluster_bootstrap_{n_cl}"

        boot = paired_macro_bootstrap(
            y,
            draws,
            [preds],
            [scores] if (scores is not None and b_scores is not None) else None,
            [b_preds],
            [b_scores] if (scores is not None and b_scores is not None) else None,
        )
        out["paired_bootstrap"] = {
            "scheme": scheme,
            "seed": args.seed,
            "left": f"{args.method} ({resolved_cal})",
            "right": f"{args.compare_to} ({b_cal})",
            **boot,
        }

    # Strict RFC-8259 JSON (allow_nan=False prevents any bare NaN or Infinity!)
    print(json.dumps(sanitize_for_json(out), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
