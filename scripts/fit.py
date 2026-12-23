#!/usr/bin/env python3
"""Formal DEV Fit / DEV Cal fitting and held-out test-set prediction CLI.

Aligned with the frozen experimental protocol:
  - Unified per-split subdirectory cache layout (<cache-dir>/<split>/bge_m3_embeddings.npz and <safe_bb>_raw_outputs.npz).
  - Strict item_ids alignment verification against data/{core,external}/<split>.jsonl (never assumes positional order).
  - Supports both 7-layer CV LayerProbe selection (exact tie-break (round(auroc, 6), -C, layer_num)) and frozen single-layer fitting.
  - Exact leak-free 5-fold OOF ConfCascade-Probe & ConfCascade-Fusion training (BGE OOF C=0.01; Stage-2 fuser C=1.0).
  - Saves complete reloadable model bundle (.json + .npz) and supports --mode predict outputting evaluate.py-compatible .npz files.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import logit as sp_logit

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.baselines.fusion import (
    compute_oof_bge_scores,
    compute_oof_state_fusion_logits,
    fit_bge_lr_head,
    fit_surface_fusion_heads,
    score_bge_lr_head,
    score_surface_fusion_heads,
)
from src.confcascade.calibration import apply_threshold, select_cp_threshold, select_nominal_threshold
from src.confcascade.cascade import ConfCascade, OODGuard
from src.layerprobe.probe import LayerProbe, LayerProbePlusDirect


def safe_name(bb: str) -> str:
    return re.sub(r"[.-]", "_", bb)


def load_split_metadata(split: str) -> Tuple[List[str], np.ndarray, np.ndarray, Optional[np.ndarray]]:
    p = REPO_ROOT / (f"data/core/{split}.jsonl" if split in ("dev_fit", "dev_cal", "eval", "temporal") else f"data/external/{split}.jsonl")
    with p.open("r", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    ids = [r["id"] for r in rows]
    y = np.array([int(r["admission_label"]) for r in rows], dtype=np.int8)
    strata = np.array([f"{r['platform']}|{r.get('source_stratum', r.get('orig_informativeness', r.get('item_role', '')))}" for r in rows])
    clusters = np.array([r["cluster_id"] for r in rows]) if "cluster_id" in rows[0] else None
    return ids, y, strata, clusters


def align_npz_by_ids(npz_path: Path, expected_ids: List[str]) -> Tuple[np.lib.npyio.NpzFile, np.ndarray]:
    arr = np.load(npz_path, allow_pickle=False)
    cached_ids = [str(x) for x in arr["item_ids"]]
    id_to_idx = {iid: i for i, iid in enumerate(cached_ids)}
    missing = [iid for iid in expected_ids if iid not in id_to_idx]
    if missing:
        raise KeyError(f"{npz_path}: missing {len(missing)} expected item_ids (e.g., {missing[:3]}).")
    perm = np.array([id_to_idx[iid] for iid in expected_ids], dtype=np.int64)
    return arr, perm


def load_split_caches(cache_dir: Path, split: str, backbone: str) -> Dict:
    ids, y, strata, clusters = load_split_metadata(split)
    sp_dir = cache_dir / split
    bge_npz, bge_perm = align_npz_by_ids(sp_dir / "bge_m3_embeddings.npz", ids)
    llm_npz, llm_perm = align_npz_by_ids(sp_dir / f"{safe_name(backbone)}_raw_outputs.npz", ids)

    hs = llm_npz["hidden_states"][llm_perm]
    layers = [int(x) for x in llm_npz["layers"]] if "layers" in llm_npz.files else [0]
    if hs.ndim == 2:
        hs = hs[:, None, :]

    return {
        "ids": ids,
        "y": y,
        "strata": strata,
        "clusters": clusters,
        "X_bge": bge_npz["embeddings"][bge_perm].astype(np.float32),
        "direct_logits": llm_npz["direct_logits"][llm_perm].astype(np.float64),
        "validity_logits": llm_npz["validity_logits"][llm_perm].astype(np.float64),
        "ext_states": llm_npz["ext_states"][llm_perm],
        "layers": layers,
        "hidden_states": hs,
    }


def run_fit(args) -> None:
    fit_c = load_split_caches(args.cache_dir, "dev_fit", args.backbone)
    cal_c = load_split_caches(args.cache_dir, "dev_cal", args.backbone)
    y_fit, y_cal = fit_c["y"], cal_c["y"]

    # 1. BGE-M3 + LR (formal C=0.01) & leak-free OOF BGE scores + 5-NN OOD Guard
    bge_head = fit_bge_lr_head(fit_c["X_bge"], y_fit, C=0.01)
    s_bge_oof = compute_oof_bge_scores(fit_c["X_bge"], y_fit, C=0.01, seed=args.seed)
    s_bge_cal = score_bge_lr_head(cal_c["X_bge"], bge_head)
    op_bge = select_nominal_threshold(s_bge_cal, y_cal, alpha=args.alpha)
    ood_guard = OODGuard.fit(fit_c["X_bge"], k=5, percentile=95.0)

    # 2. Surface & Failure-State Fusion heads + leak-free OOF State-Fusion logits
    surf_params = fit_surface_fusion_heads(
        fit_c["direct_logits"], fit_c["validity_logits"], fit_c["ext_states"], y_fit
    )
    oof_sf_logit = compute_oof_state_fusion_logits(
        fit_c["direct_logits"], fit_c["validity_logits"], fit_c["ext_states"], y_fit, seed=args.seed
    )
    fit_surf = score_surface_fusion_heads(fit_c["direct_logits"], fit_c["validity_logits"], fit_c["ext_states"], surf_params)
    cal_surf = score_surface_fusion_heads(cal_c["direct_logits"], cal_c["validity_logits"], cal_c["ext_states"], surf_params)

    # 3. LayerProbe (full 7-layer CV or selected layer) + LayerProbe+Direct
    layer_dict_fit = {lnum: fit_c["hidden_states"][:, li, :] for li, lnum in enumerate(fit_c["layers"])}
    if args.layer is not None:
        if args.layer not in layer_dict_fit:
            raise ValueError(f"Requested --layer {args.layer} not found in cached layers {fit_c['layers']}.")
        layer_dict_fit = {args.layer: layer_dict_fit[args.layer]}

    lp, oof_lp, cv_records = LayerProbe.fit_with_cv(layer_dict_fit, y_fit, seed=args.seed)
    sel_li_cal = cal_c["layers"].index(lp.layer)
    lp_cal_scores = lp.score(cal_c["hidden_states"][:, sel_li_cal, :])

    lp_dir = LayerProbePlusDirect.fit(oof_lp, fit_surf["zd"], y_fit)
    lp_dir_cal_scores = lp_dir.score(lp_cal_scores, cal_surf["zd"])

    # 4. OOF ConfCascade-Probe & ConfCascade-Fusion
    sf_cal_logit = sp_logit(np.clip(cal_surf["State_Fusion"], 1e-6, 1.0 - 1e-6))
    cc_probe = ConfCascade.fit_from_oof(
        s_bge_oof, oof_lp, y_fit, s_bge_cal, cal_c["X_bge"], y_cal, ood_guard=ood_guard
    )
    cc_fusion = ConfCascade.fit_from_oof(
        s_bge_oof, oof_sf_logit, y_fit, s_bge_cal, cal_c["X_bge"], y_cal, ood_guard=ood_guard
    )

    cal_route = cc_probe.route(s_bge_cal, cal_c["X_bge"])
    cc_probe_cal = cc_probe.score(s_bge_cal, lp_cal_scores, cal_route["escalate_flag"])
    cc_fusion_cal = cc_fusion.score(s_bge_cal, sf_cal_logit, cal_route["escalate_flag"])

    # 5. Calibrate all Nominal (alpha=0.20, max_fp=23) and Clopper-Pearson (delta=0.15, max_fp=18) operating points strictly on DEV Cal
    ops = {
        "BGE_M3_LR_Nom": op_bge,
        "Direct_Nom": select_nominal_threshold(cal_surf["Direct"], y_cal, alpha=args.alpha),
        "Extraction_Nom": select_nominal_threshold(cal_surf["Extraction"], y_cal, alpha=args.alpha),
        "Mask_Fusion_Nom": select_nominal_threshold(cal_surf["Mask_Fusion"], y_cal, alpha=args.alpha),
        "State_Fusion_Nom": select_nominal_threshold(cal_surf["State_Fusion"], y_cal, alpha=args.alpha),
        "State_Fusion_CP": select_cp_threshold(cal_surf["State_Fusion"], y_cal, alpha=args.alpha, delta=args.delta),
        "Margin_Router_Nom": select_nominal_threshold(cal_surf["Margin_Router"], y_cal, alpha=args.alpha),
        "LayerProbe_Nom": select_nominal_threshold(lp_cal_scores, y_cal, alpha=args.alpha),
        "LayerProbe_CP": select_cp_threshold(lp_cal_scores, y_cal, alpha=args.alpha, delta=args.delta),
        "LayerProbe_PlusDirect_Nom": select_nominal_threshold(lp_dir_cal_scores, y_cal, alpha=args.alpha),
        "ConfCascade_Fusion_Nom": select_nominal_threshold(cc_fusion_cal, y_cal, alpha=args.alpha),
        "ConfCascade_Fusion_CP": select_cp_threshold(cc_fusion_cal, y_cal, alpha=args.alpha, delta=args.delta),
        "ConfCascade_Probe_Nom": select_nominal_threshold(cc_probe_cal, y_cal, alpha=args.alpha),
        "ConfCascade_Probe_CP": select_cp_threshold(cc_probe_cal, y_cal, alpha=args.alpha, delta=args.delta),
    }

    bundle = {
        "backbone": args.backbone,
        "seed": args.seed,
        "alpha": args.alpha,
        "delta": args.delta,
        "bge_head": bge_head,
        "surface_params": surf_params,
        "layerprobe": lp.to_dict(),
        "layerprobe_plus_direct": lp_dir.to_dict(),
        "confcascade_probe": cc_probe.to_dict(),
        "confcascade_fusion": cc_fusion.to_dict(),
        "operating_points": ops,
        "cv_records": cv_records,
    }
    args.model_bundle.parent.mkdir(parents=True, exist_ok=True)
    args.model_bundle.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.model_bundle.with_suffix(".ood.npz"), E_fit_l2=ood_guard.E_fit_l2)
    print(
        f"[FIT] {args.backbone}: best_layer={lp.layer}, best_C={lp.C}, fit_cv_auroc={lp.fit_cv_auroc:.6f}, "
        f"tau_ood={ood_guard.tau_ood:.6f}, tau_reject={cc_probe.tau_reject:.6f} -> {args.model_bundle}"
    )


def run_predict(args) -> None:
    bundle = json.loads(args.model_bundle.read_text(encoding="utf-8"))
    E_fit_l2 = np.load(args.model_bundle.with_suffix(".ood.npz"), allow_pickle=False)["E_fit_l2"]
    bb = bundle["backbone"]
    sbb = safe_name(bb)

    te = load_split_caches(args.cache_dir, args.split, bb)
    ops = bundle["operating_points"]

    s_bge = score_bge_lr_head(te["X_bge"], bundle["bge_head"])
    p_bge = apply_threshold(s_bge, float(ops["BGE_M3_LR_Nom"]["threshold"]))

    surf = score_surface_fusion_heads(te["direct_logits"], te["validity_logits"], te["ext_states"], bundle["surface_params"])

    lp = LayerProbe.from_dict(bundle["layerprobe"])
    li = te["layers"].index(lp.layer)
    s_lp = lp.score(te["hidden_states"][:, li, :])
    lp_dir = LayerProbePlusDirect.from_dict(bundle["layerprobe_plus_direct"])
    s_lp_dir = lp_dir.score(s_lp, surf["zd"])

    cc_probe = ConfCascade.from_dict(bundle["confcascade_probe"], E_fit_l2)
    cc_fusion = ConfCascade.from_dict(bundle["confcascade_fusion"], E_fit_l2)
    rt = cc_probe.route(s_bge, te["X_bge"])
    sf_logit = sp_logit(np.clip(surf["State_Fusion"], 1e-6, 1.0 - 1e-6))
    s_cc_probe = cc_probe.score(s_bge, s_lp, rt["escalate_flag"])
    s_cc_fusion = cc_fusion.score(s_bge, sf_logit, rt["escalate_flag"])

    is_core = args.split in ("eval", "temporal")
    sp_pref = f"{args.split}__" if is_core else ""
    bb_pref = f"{sp_pref}{sbb}__"

    out_arrays = {
        f"{sp_pref}item_ids": np.array(te["ids"]),
        f"{sp_pref}y": te["y"],
        f"{sp_pref}BGE_M3_LR__score": s_bge,
        f"{sp_pref}BGE_M3_LR__pred": p_bge,
        f"{sp_pref}shared__ood_dist": rt["ood_dist"],
        f"{sp_pref}shared__ood_flag": rt["ood_flag"],
        f"{sp_pref}shared__escalate_flag": rt["escalate_flag"],
        f"{bb_pref}Direct__score": surf["Direct"],
        f"{bb_pref}Direct__pred": apply_threshold(surf["Direct"], float(ops["Direct_Nom"]["threshold"])),
        f"{bb_pref}Extraction__score": surf["Extraction"],
        f"{bb_pref}Extraction__pred": apply_threshold(surf["Extraction"], float(ops["Extraction_Nom"]["threshold"])),
        f"{bb_pref}Mask_Fusion__score": surf["Mask_Fusion"],
        f"{bb_pref}Mask_Fusion__pred": apply_threshold(surf["Mask_Fusion"], float(ops["Mask_Fusion_Nom"]["threshold"])),
        f"{bb_pref}State_Fusion__score": surf["State_Fusion"],
        f"{bb_pref}State_Fusion__Nom_pred": apply_threshold(surf["State_Fusion"], float(ops["State_Fusion_Nom"]["threshold"])),
        f"{bb_pref}State_Fusion__CP_pred": apply_threshold(surf["State_Fusion"], float(ops["State_Fusion_CP"]["threshold"])),
        f"{bb_pref}Margin_Router__score": surf["Margin_Router"],
        f"{bb_pref}Margin_Router__pred": apply_threshold(surf["Margin_Router"], float(ops["Margin_Router_Nom"]["threshold"])),
        f"{bb_pref}LayerProbe__score": s_lp,
        f"{bb_pref}LayerProbe__Nom_pred": apply_threshold(s_lp, float(ops["LayerProbe_Nom"]["threshold"])),
        f"{bb_pref}LayerProbe__CP_pred": apply_threshold(s_lp, float(ops["LayerProbe_CP"]["threshold"])),
        f"{bb_pref}LayerProbe_PlusDirect__score": s_lp_dir,
        f"{bb_pref}LayerProbe_PlusDirect__Nom_pred": apply_threshold(s_lp_dir, float(ops["LayerProbe_PlusDirect_Nom"]["threshold"])),
        f"{bb_pref}ConfCascade_Fusion__score": s_cc_fusion,
        f"{bb_pref}ConfCascade_Fusion__Nom_pred": apply_threshold(s_cc_fusion, float(ops["ConfCascade_Fusion_Nom"]["threshold"])),
        f"{bb_pref}ConfCascade_Fusion__CP_pred": apply_threshold(s_cc_fusion, float(ops["ConfCascade_Fusion_CP"]["threshold"])),
        f"{bb_pref}ConfCascade_Probe__score": s_cc_probe,
        f"{bb_pref}ConfCascade_Probe__Nom_pred": apply_threshold(s_cc_probe, float(ops["ConfCascade_Probe_Nom"]["threshold"])),
        f"{bb_pref}ConfCascade_Probe__CP_pred": apply_threshold(s_cc_probe, float(ops["ConfCascade_Probe_CP"]["threshold"])),
        f"{bb_pref}ext_state": te["ext_states"],
    }
    if is_core:
        out_arrays[f"{sp_pref}strata"] = te["strata"]
    else:
        ds_label = "CrisisLexT26" if args.split == "crisislext26" else "RumourEval2019_Reddit"
        out_arrays["datasets"] = np.array([ds_label] * len(te["ids"]))
        out_arrays["clusters"] = te["clusters"]

    args.out_predictions.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_predictions, **out_arrays)
    print(f"[PREDICT] {bb} on {args.split} (n={len(te['ids'])}) -> {args.out_predictions}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit frozen-backbone admission bundle on DEV Fit/Cal and score test splits.")
    parser.add_argument("--mode", choices=["fit", "predict"], default="fit")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Root cache dir containing per-split subdirectories.")
    parser.add_argument("--backbone", type=str, required=True, help="Backbone name (e.g., Qwen2.5-7B).")
    parser.add_argument("--model-bundle", type=Path, required=True, help="Path to save (fit) or load (predict) fitted JSON bundle.")
    parser.add_argument("--split", type=str, default="eval", choices=["eval", "temporal", "crisislext26", "rumoureval_reddit"], help="Target split for --mode predict.")
    parser.add_argument("--out-predictions", type=Path, default=None, help="Output .npz path for --mode predict (compatible with scripts/evaluate.py).")
    parser.add_argument("--layer", type=int, default=None, help="Optional single layer index (default: full 7-layer CV selection).")
    parser.add_argument("--alpha", type=float, default=0.20)
    parser.add_argument("--delta", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260928)
    args = parser.parse_args()

    if args.mode == "fit":
        run_fit(args)
    else:
        if args.out_predictions is None:
            raise ValueError("--out-predictions is required when --mode predict.")
        run_predict(args)


if __name__ == "__main__":
    main()
