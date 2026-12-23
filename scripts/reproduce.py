#!/usr/bin/env python3
"""Path A CPU Reproduction: Recompute ALL 78 headline rows (510 numerical metrics) across all 4 test sets
and optional 10,000x formal stratified/cluster paired bootstrap CIs directly from results/predictions/*.npz.

Never reads pre-computed summary CSVs or hardcodes paper metrics.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.bootstrap import make_cluster_draws, make_stratified_draws, paired_macro_bootstrap
from src.evaluation.metrics import compute_complete_stream_metrics

BACKBONES = [
    ("Qwen2.5-7B", "Qwen2_5_7B"),
    ("Mistral-7B", "Mistral_7B"),
    ("Phi-4-mini", "Phi_4_mini"),
    ("GLM-4-9B", "GLM_4_9B"),
    ("Qwen3-14B", "Qwen3_14B"),
    ("Gemma3-12B", "Gemma3_12B"),
]

METRICS_7 = ["Retention", "FPR", "Precision", "F1", "AUROC", "PR_AUC", "pAUC_std"]


def _macro_avg(dicts: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for k in keys:
        vals = [float(d[k]) for d in dicts if d.get(k) is not None and np.isfinite(d[k])]
        out[k] = float(np.mean(vals)) if len(vals) == len(dicts) else (float(np.mean(vals)) if vals else None)
    return out


def eval_core_split(core_npz, split: str) -> List[Dict[str, Any]]:
    """Recompute all 19 formal rows for Eval (n=564) or Temporal (n=329) directly from frozen predictions."""
    y = core_npz[f"{split}__y"]
    rows: List[Dict[str, Any]] = []

    # 6 shared non-LLM baselines
    shared_specs = [
        ("TF-IDF + LR", "TFIDF_LR", True, "fail_closed"),
        ("BGE-M3 + LR", "BGE_M3_LR", True, "fail_closed"),
        ("EVENTX-RoBERTa (Calibrated)", "EVENTX_RoBERTa", True, "fail_closed"),
        ("EVENTX-T5 (Calibrated)", "EVENTX_T5", True, "fail_closed"),
        ("EVENTX-RoBERTa (Candidate)", "EVENTX_RoBERTa_Candidate", False, "binary_only"),
        ("EVENTX-T5 (Candidate)", "EVENTX_T5_Candidate", False, "binary_only"),
    ]
    for label, prefix, has_score, ptype in shared_specs:
        sc = core_npz[f"{split}__{prefix}__score"] if has_score else None
        pr = core_npz[f"{split}__{prefix}__pred"]
        m = compute_complete_stream_metrics(y, pr, scores=sc, policy_type=ptype)
        rows.append({
            "dataset": split.capitalize(),
            "method": label,
            "calibration": "Nominal",
            "fpr_le_20_count": "1/1" if (m["FPR"] is not None and m["FPR"] <= 0.20 + 1e-12) else "0/1",
            **{k: m[k] for k in METRICS_7},
            "overall_score_coverage": m["overall_score_coverage"],
            "upstream_pos_loss_count": m["upstream_pos_loss_count"],
        })

    # 13 LLM routes (6-backbone macro average)
    llm_specs = [
        ("Direct", "Direct", "none", True, "fail_closed"),
        ("Extraction", "Extraction", "none", True, "fail_closed"),
        ("Extract-Fallback", "Extract_Fallback", "none", False, "binary_only"),
        ("Mask-Fusion", "Mask_Fusion", "none", True, "fail_closed"),
        ("State-Fusion", "State_Fusion", "Nom", True, "fail_closed"),
        ("State-Fusion", "State_Fusion", "CP", True, "fail_closed"),
        ("Margin-Router", "Margin_Router", "none", True, "fail_closed"),
        ("LayerProbe", "LayerProbe", "Nom", True, "fail_closed"),
        ("LayerProbe", "LayerProbe", "CP", True, "fail_closed"),
        ("ConfCascade-Fusion", "ConfCascade_Fusion", "Nom", True, "fail_closed"),
        ("ConfCascade-Fusion", "ConfCascade_Fusion", "CP", True, "fail_closed"),
        ("ConfCascade-Probe", "ConfCascade_Probe", "Nom", True, "fail_closed"),
        ("ConfCascade-Probe", "ConfCascade_Probe", "CP", True, "fail_closed"),
    ]
    for label, mkey, cal, has_score, ptype in llm_specs:
        per_bb = []
        for _, sbb in BACKBONES:
            pkey = f"{split}__{sbb}__{mkey}__{cal}_pred" if cal != "none" else f"{split}__{sbb}__{mkey}__pred"
            skey = f"{split}__{sbb}__{mkey}__score"
            sc = core_npz[skey] if has_score else None
            per_bb.append(compute_complete_stream_metrics(y, core_npz[pkey], scores=sc, policy_type=ptype))
        avg = _macro_avg(per_bb, METRICS_7 + ["overall_score_coverage", "upstream_pos_loss_count"])
        fpr_pass = sum(1 for d in per_bb if d["FPR"] is not None and d["FPR"] <= 0.20 + 1e-12)
        cal_lbl = "CP" if cal == "CP" else "Nominal"
        rows.append({
            "dataset": split.capitalize(),
            "method": label,
            "calibration": cal_lbl,
            "fpr_le_20_count": f"{fpr_pass}/6",
            **avg,
        })
    return rows


def eval_external_split(ext_npz, ds_name: str) -> List[Dict[str, Any]]:
    """Recompute all 20 formal rows for CrisisLexT26 (n=180) or RumourEval2019_Reddit (n=180)."""
    mask = ext_npz["datasets"] == ds_name
    y = ext_npz["y"][mask]
    rows: List[Dict[str, Any]] = []

    shared_specs = [
        ("TF-IDF + LR", "TFIDF_LR", True, "fail_closed"),
        ("BGE-M3 + LR", "BGE_M3_LR", True, "fail_closed"),
        ("EVENTX-RoBERTa (Calibrated)", "EVENTX_RoBERTa", True, "fail_closed"),
        ("EVENTX-T5 (Calibrated)", "EVENTX_T5", True, "fail_closed"),
        ("EVENTX-RoBERTa (Native Cand)", "EVENTX_RoBERTa_Candidate", False, "binary_only"),
        ("EVENTX-T5 (Native Cand)", "EVENTX_T5_Candidate", False, "binary_only"),
    ]
    for label, prefix, has_score, ptype in shared_specs:
        sc = ext_npz[f"{prefix}__score"][mask] if has_score else None
        pr = ext_npz[f"{prefix}__pred"][mask]
        m = compute_complete_stream_metrics(y, pr, scores=sc, policy_type=ptype)
        rows.append({
            "dataset": ds_name,
            "method": label,
            "calibration": "Nominal",
            "fpr_le_20_count": "1/1" if (m["FPR"] is not None and m["FPR"] <= 0.20 + 1e-12) else "0/1",
            **{k: m[k] for k in METRICS_7},
            "overall_score_coverage": m["overall_score_coverage"],
            "upstream_pos_loss_count": m["upstream_pos_loss_count"],
        })

    llm_specs = [
        ("Direct", "Direct", "none", True, "fail_closed"),
        ("Extraction", "Extraction", "none", True, "fail_closed"),
        ("Extract-Fallback", "Extract_Fallback", "none", False, "binary_only"),
        ("Mask-Fusion", "Mask_Fusion", "none", True, "fail_closed"),
        ("State-Fusion", "State_Fusion", "Nom", True, "fail_closed"),
        ("State-Fusion", "State_Fusion", "CP", True, "fail_closed"),
        ("Margin-Router", "Margin_Router", "none", True, "fail_closed"),
        ("LayerProbe", "LayerProbe", "Nom", True, "fail_closed"),
        ("LayerProbe", "LayerProbe", "CP", True, "fail_closed"),
        ("LayerProbe + Direct", "LayerProbe_PlusDirect", "Nom", True, "fail_closed"),
        ("ConfCascade-Fusion", "ConfCascade_Fusion", "Nom", True, "fail_closed"),
        ("ConfCascade-Fusion", "ConfCascade_Fusion", "CP", True, "fail_closed"),
        ("ConfCascade-Probe", "ConfCascade_Probe", "Nom", True, "fail_closed"),
        ("ConfCascade-Probe", "ConfCascade_Probe", "CP", True, "fail_closed"),
    ]
    for label, mkey, cal, has_score, ptype in llm_specs:
        per_bb = []
        for _, sbb in BACKBONES:
            pkey = f"{sbb}__{mkey}__{cal}_pred" if cal != "none" else f"{sbb}__{mkey}__pred"
            skey = f"{sbb}__{mkey}__score"
            sc = ext_npz[skey][mask] if has_score else None
            per_bb.append(compute_complete_stream_metrics(y, ext_npz[pkey][mask], scores=sc, policy_type=ptype))
        avg = _macro_avg(per_bb, METRICS_7 + ["overall_score_coverage", "upstream_pos_loss_count"])
        fpr_pass = sum(1 for d in per_bb if d["FPR"] is not None and d["FPR"] <= 0.20 + 1e-12)
        cal_lbl = "CP" if cal == "CP" else "Nominal"
        rows.append({
            "dataset": ds_name,
            "method": label,
            "calibration": cal_lbl,
            "fpr_le_20_count": f"{fpr_pass}/6",
            **avg,
        })
    return rows


def run_formal_bootstrap(core_npz, ext_npz, n_boot: int = 10000, seed: int = 20260928) -> List[Dict[str, Any]]:
    """Recompute key headline 6-backbone paired stratified/cluster bootstrap intervals from predictions."""
    boot_rows: List[Dict[str, Any]] = []

    def _get_core(sp: str, mkey: str, cal: str):
        if mkey == "BGE_M3_LR":
            p = core_npz[f"{sp}__BGE_M3_LR__pred"]
            s = core_npz[f"{sp}__BGE_M3_LR__score"]
            return [p] * 6, [s] * 6
        preds, scores = [], []
        for _, sbb in BACKBONES:
            pk = f"{sp}__{sbb}__{mkey}__{cal}_pred" if cal != "none" else f"{sp}__{sbb}__{mkey}__pred"
            sk = f"{sp}__{sbb}__{mkey}__score"
            preds.append(core_npz[pk])
            scores.append(core_npz[sk])
        return preds, scores

    core_pairs = [
        ("LayerProbe (Nom)", "LayerProbe", "Nom", "Direct", "Direct", "none"),
        ("LayerProbe (Nom)", "LayerProbe", "Nom", "State-Fusion (Nom)", "State_Fusion", "Nom"),
        ("LayerProbe (Nom)", "LayerProbe", "Nom", "BGE-M3 + LR", "BGE_M3_LR", "none"),
        ("ConfCascade-Probe (CP)", "ConfCascade_Probe", "CP", "State-Fusion (Nom)", "State_Fusion", "Nom"),
        ("ConfCascade-Probe (CP)", "ConfCascade_Probe", "CP", "BGE-M3 + LR", "BGE_M3_LR", "none"),
        ("ConfCascade-Probe (CP)", "ConfCascade_Probe", "CP", "LayerProbe (Nom)", "LayerProbe", "Nom"),
    ]
    for sp in ("eval", "temporal"):
        y = core_npz[f"{sp}__y"]
        strata = core_npz[f"{sp}__strata"]
        draws, _, _ = make_stratified_draws(y, strata, n_boot=n_boot, seed=seed)
        # Filter to valid draws matching formal run_full_6bb_eval.py (both classes present)
        valid_draws = [d for d in draws if (y[d] == 1).any() and (y[d] == 0).any()]
        for ln, lk, lc, rn, rk, rc in core_pairs:
            lp, ls = _get_core(sp, lk, lc)
            rp, rs = _get_core(sp, rk, rc)
            res = paired_macro_bootstrap(y, valid_draws, lp, ls, rp, rs)
            boot_rows.append({"dataset": sp.capitalize(), "scheme": "stratified_platform_source", "comparison": f"{ln} - {rn}", **res})

    def _get_ext(mask, mkey: str, cal: str):
        if mkey == "BGE_M3_LR":
            p = ext_npz["BGE_M3_LR__pred"][mask]
            s = ext_npz["BGE_M3_LR__score"][mask]
            return [p] * 6, [s] * 6
        preds, scores = [], []
        for _, sbb in BACKBONES:
            pk = f"{sbb}__{mkey}__{cal}_pred" if cal != "none" else f"{sbb}__{mkey}__pred"
            sk = f"{sbb}__{mkey}__score"
            preds.append(ext_npz[pk][mask])
            scores.append(ext_npz[sk][mask])
        return preds, scores

    ext_pairs = [
        ("LayerProbe (Nom)", "LayerProbe", "Nom", "Direct", "Direct", "none"),
        ("LayerProbe (Nom)", "LayerProbe", "Nom", "BGE-M3 + LR", "BGE_M3_LR", "none"),
        ("LayerProbe (Nom)", "LayerProbe", "Nom", "State-Fusion (Nom)", "State_Fusion", "Nom"),
        ("ConfCascade-Probe (CP)", "ConfCascade_Probe", "CP", "LayerProbe (Nom)", "LayerProbe", "Nom"),
        ("ConfCascade-Probe (CP)", "ConfCascade_Probe", "CP", "BGE-M3 + LR", "BGE_M3_LR", "none"),
        ("ConfCascade-Probe (CP)", "ConfCascade_Probe", "CP", "State-Fusion (Nom)", "State_Fusion", "Nom"),
    ]
    for ds_name in ("CrisisLexT26", "RumourEval2019_Reddit"):
        mask = ext_npz["datasets"] == ds_name
        y = ext_npz["y"][mask]
        clusters = ext_npz["clusters"][mask]
        draws, n_cl = make_cluster_draws(clusters, n_boot=n_boot, seed=seed)
        for ln, lk, lc, rn, rk, rc in ext_pairs:
            lp, ls = _get_ext(mask, lk, lc)
            rp, rs = _get_ext(mask, rk, rc)
            res = paired_macro_bootstrap(y, draws, lp, ls, rp, rs)
            boot_rows.append({"dataset": ds_name, "scheme": f"cluster_{n_cl}", "comparison": f"{ln} - {rn}", **res})

    return boot_rows


def _fmt_pct(v: Optional[float]) -> str:
    return f"{100 * v:7.2f}%" if v is not None else "    --  "


def _fmt_dec(v: Optional[float]) -> str:
    return f"{v:7.4f}" if v is not None else "   --  "


def print_table(title: str, rows: List[Dict[str, Any]]) -> None:
    print(f"\n=== {title} ({len(rows)} rows) ===")
    print(f"{'Method':<30s} {'Cal':<7s} {'Ret':>8s} {'FPR':>8s} {'Prec':>8s} {'F1':>8s} {'AUROC':>7s} {'PR-AUC':>7s} {'pAUC':>7s} {'<=20%':>6s}")
    print("-" * 106)
    for r in rows:
        print(
            f"{r['method']:<30s} {r['calibration']:<7s} "
            f"{_fmt_pct(r['Retention'])} {_fmt_pct(r['FPR'])} {_fmt_pct(r['Precision'])} {_fmt_pct(r['F1'])} "
            f"{_fmt_dec(r['AUROC'])} {_fmt_dec(r['PR_AUC'])} {_fmt_dec(r['pAUC_std'])} {r['fpr_le_20_count']:>6s}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all 78 rows (510 metrics) and optional formal bootstrap on CPU.")
    parser.add_argument("--from-predictions", action="store_true", help="Reproduce directly from results/predictions/*.npz.")
    parser.add_argument("--bootstrap", action="store_true", help="Also recompute formal stratified/cluster paired bootstrap CIs.")
    parser.add_argument("--n-boot", type=int, default=10000, help="Bootstrap resamples when --bootstrap is enabled (default: 10000).")
    parser.add_argument("--seed", type=int, default=20260928, help="Bootstrap RNG seed (default: 20260928).")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional CSV output path for reproduced 78-row summary.")
    parser.add_argument("--out-boot-csv", type=Path, default=None, help="Optional CSV output path for bootstrap results.")
    args = parser.parse_args()

    if not args.from_predictions:
        print("Use --from-predictions for instant CPU reproduction from results/predictions/.\n"
              "Add --bootstrap to recompute formal 10,000x stratified/cluster paired bootstrap CIs.")
        sys.exit(0)

    pred_dir = REPO_ROOT / "results/predictions"
    core_npz = np.load(pred_dir / "core_eval_temporal_predictions.npz", allow_pickle=False)
    ext_npz = np.load(pred_dir / "external_360_predictions.npz", allow_pickle=False)

    all_rows: List[Dict[str, Any]] = []
    for sp, title in [("eval", "Core Eval (n=564)"), ("temporal", "Core Temporal (n=329)")]:
        r = eval_core_split(core_npz, sp)
        print_table(title, r)
        all_rows.extend(r)

    for ds, title in [("CrisisLexT26", "External CrisisLexT26 (n=180)"), ("RumourEval2019_Reddit", "External RumourEval 2019 Reddit (n=180)")]:
        r = eval_external_split(ext_npz, ds)
        print_table(title, r)
        all_rows.extend(r)

    print(f"\n[SUMMARY] Recomputed {len(all_rows)} rows directly from sanitized frozen predictions.")

    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        fields = ["dataset", "method", "calibration", "Retention", "FPR", "Precision", "F1", "AUROC", "PR_AUC", "pAUC_std", "overall_score_coverage", "upstream_pos_loss_count", "fpr_le_20_count"]
        with args.out_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(all_rows)
        print(f"Saved 78-row reproduction CSV -> {args.out_csv}")

    if args.bootstrap:
        print(f"\n=== Running Formal Paired Stratified/Cluster Bootstrap (B={args.n_boot}, seed={args.seed}) ===")
        b_rows = run_formal_bootstrap(core_npz, ext_npz, n_boot=args.n_boot, seed=args.seed)
        for r in b_rows:
            f1_ci = f"[{100*r['ci_F1'][0]:+.2f}, {100*r['ci_F1'][1]:+.2f}]" if r["ci_F1"] else "N/A"
            auc_ci = f"[{100*r['ci_AUROC'][0]:+.2f}, {100*r['ci_AUROC'][1]:+.2f}]" if r["ci_AUROC"] else "N/A"
            print(f"  {r['dataset']:<22s} {r['comparison']:<44s} dF1={100*r['delta_F1']:+6.2f} {f1_ci:<18s} dAUC={100*r['delta_AUROC']:+6.2f} {auc_ci}")
        if args.out_boot_csv:
            args.out_boot_csv.parent.mkdir(parents=True, exist_ok=True)
            fields = ["dataset", "scheme", "comparison", "total_B", "zero_pos_draws", "valid_B_Ret", "valid_B_FPR", "valid_B_F1", "valid_B_AUROC", "delta_Retention", "ci_Retention", "delta_FPR", "ci_FPR", "delta_F1", "ci_F1", "delta_AUROC", "ci_AUROC"]
            with args.out_boot_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(b_rows)
            print(f"Saved bootstrap CSV -> {args.out_boot_csv}")


if __name__ == "__main__":
    main()
