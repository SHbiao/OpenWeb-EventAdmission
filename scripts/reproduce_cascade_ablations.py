#!/usr/bin/env python3
"""Reproduce ConfCascade component ablations (Full Ensemble, w/o OOD, Original CCP, LayerProbe CP),
OOD guard routing analysis, and long-input (EA-CORE-1100) common-subset sensitivity directly from
public frozen predictions (results/predictions/*.npz) and frozen fuser parameters (configs/layerprobe_confcascade_config.json).

Zero hardcoded numerical results.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.special import expit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.confcascade.calibration import apply_threshold
from src.evaluation.metrics import compute_complete_stream_metrics

BACKBONES = [
    ("Qwen2.5-7B", "Qwen2_5_7B"),
    ("Mistral-7B", "Mistral_7B"),
    ("Phi-4-mini", "Phi_4_mini"),
    ("GLM-4-9B", "GLM_4_9B"),
    ("Qwen3-14B", "Qwen3_14B"),
    ("Gemma3-12B", "Gemma3_12B"),
]


def recompute_cascade_ablations(repo_root: Path = REPO_ROOT) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    cfg = json.loads((repo_root / "configs/layerprobe_confcascade_config.json").read_text(encoding="utf-8"))
    cz = np.load(repo_root / "results/predictions/core_eval_temporal_predictions.npz", allow_pickle=False)
    ez = np.load(repo_root / "results/predictions/external_360_predictions.npz", allow_pickle=False)

    ood_tau = float(cfg["shared_cascade_thresholds"]["ood_tau"])
    tau_reject = float(cfg["shared_cascade_thresholds"]["tau_reject"])
    er_scale = float(cfg["hyperparameters"]["early_reject_score_scale"])

    datasets = []
    for sp, label in [("eval", "Eval"), ("temporal", "Temporal")]:
        datasets.append({
            "dataset": label,
            "y": cz[f"{sp}__y"].astype(np.int8),
            "s_bge": cz[f"{sp}__BGE_M3_LR__score"].astype(np.float64),
            "ood_dist": cz[f"{sp}__shared__ood_dist"].astype(np.float64),
            "ood_flag": cz[f"{sp}__shared__ood_flag"].astype(bool),
            "er_orig": cz[f"{sp}__shared__early_reject_flag"].astype(bool),
            "get_lp": lambda sbb, _sp=sp: cz[f"{_sp}__{sbb}__LayerProbe__score"].astype(np.float64),
            "get_lp_cp": lambda sbb, _sp=sp: cz[f"{_sp}__{sbb}__LayerProbe__CP_pred"].astype(np.int8),
            "get_ccp_sc": lambda sbb, _sp=sp: cz[f"{_sp}__{sbb}__ConfCascade_Probe__score"].astype(np.float64),
            "get_ccp_cp": lambda sbb, _sp=sp: cz[f"{_sp}__{sbb}__ConfCascade_Probe__CP_pred"].astype(np.int8),
        })
    ext_dss = ez["datasets"]
    for label in ("CrisisLexT26", "RumourEval2019_Reddit"):
        m = ext_dss == label
        datasets.append({
            "dataset": label,
            "y": ez["y"][m].astype(np.int8),
            "s_bge": ez["BGE_M3_LR__score"][m].astype(np.float64),
            "ood_dist": ez["shared__ood_dist"][m].astype(np.float64),
            "ood_flag": ez["shared__ood_flag"][m].astype(bool),
            "er_orig": ez["shared__early_reject_flag"][m].astype(bool),
            "get_lp": lambda sbb, _m=m: ez[f"{sbb}__LayerProbe__score"][_m].astype(np.float64),
            "get_lp_cp": lambda sbb, _m=m: ez[f"{sbb}__LayerProbe__CP_pred"][_m].astype(np.int8),
            "get_ccp_sc": lambda sbb, _m=m: ez[f"{sbb}__ConfCascade_Probe__score"][_m].astype(np.float64),
            "get_ccp_cp": lambda sbb, _m=m: ez[f"{sbb}__ConfCascade_Probe__CP_pred"][_m].astype(np.int8),
        })

    macro_rows: List[Dict[str, Any]] = []
    ood_rows: List[Dict[str, Any]] = []
    max_recon_diff = 0.0
    total_compared = 0
    total_bin_diff_full = 0
    total_bin_diff_noood = 0

    for ds in datasets:
        dname = ds["dataset"]
        y = ds["y"]
        n = len(y)
        s_bge = ds["s_bge"]
        ood_flag = ds["ood_flag"]
        er_orig = ds["er_orig"]
        assert np.array_equal(ood_flag, ds["ood_dist"] > ood_tau)
        assert np.array_equal(er_orig, (s_bge < tau_reject) & (~ood_flag))
        er_noood = s_bge < tau_reject
        ood_changed = er_noood & (~er_orig)

        per_var: Dict[str, List[Dict[str, Any]]] = {
            "LayerProbe (CP)": [],
            "Full Ensemble (CP, fixed thr)": [],
            "ConfCascade-Probe w/o OOD (CP, fixed thr)": [],
            "ConfCascade-Probe (CP)": [],
        }
        ds_pos_rescued = 0
        ds_bin_diff_noood = 0

        for bb, sbb in BACKBONES:
            mcfg = cfg["models"][bb]
            fuser = mcfg["confcascade_probe_fuser"]
            f_mean = np.asarray(fuser["scaler_mean"], dtype=np.float64)
            f_scale = np.asarray(fuser["scaler_scale"], dtype=np.float64)
            f_coef = np.asarray(fuser["coef"], dtype=np.float64)
            f_int = float(fuser["intercept"])
            thr = float(mcfg["operating_points"]["ConfCascade_Probe_CP"]["threshold"])

            s_lp = ds["get_lp"](sbb)
            p_lp = ds["get_lp_cp"](sbb)
            s_ccp_arch = ds["get_ccp_sc"](sbb)
            p_ccp_arch = ds["get_ccp_cp"](sbb)

            X = np.column_stack([s_bge, s_lp])
            s_full = expit(((X - f_mean) / f_scale) @ f_coef + f_int)
            s_ccp_recon = np.where(er_orig, er_scale * expit(s_bge), s_full)
            s_noood = np.where(er_noood, er_scale * expit(s_bge), s_full)

            max_recon_diff = max(max_recon_diff, float(np.max(np.abs(s_ccp_recon - s_ccp_arch))))
            p_full = apply_threshold(s_full, thr)
            p_noood = apply_threshold(s_noood, thr)
            assert np.array_equal(apply_threshold(s_ccp_recon, thr), p_ccp_arch)

            total_compared += n
            total_bin_diff_full += int(np.sum(p_full != p_ccp_arch))
            b_noood = int(np.sum(p_noood != p_ccp_arch))
            total_bin_diff_noood += b_noood
            ds_bin_diff_noood += b_noood
            ds_pos_rescued += int(np.sum(ood_changed & (y == 1) & (p_ccp_arch == 1) & (p_noood == 0)))

            for vname, vsc, vpr, llm_rate in [
                ("LayerProbe (CP)", s_lp, p_lp, 1.0),
                ("Full Ensemble (CP, fixed thr)", s_full, p_full, 1.0),
                ("ConfCascade-Probe w/o OOD (CP, fixed thr)", s_noood, p_noood, float(np.mean(~er_noood))),
                ("ConfCascade-Probe (CP)", s_ccp_arch, p_ccp_arch, float(np.mean(~er_orig))),
            ]:
                met = compute_complete_stream_metrics(y, vpr, scores=vsc, policy_type="fail_closed")
                met["llm_eval_rate"] = llm_rate
                met["llm_eval_count"] = int(round(llm_rate * n))
                met["binary_diffs_vs_ccp"] = int(np.sum(vpr != p_ccp_arch))
                per_var[vname].append(met)

        for vname, mlist in per_var.items():
            fpr_pass = sum(1 for m in mlist if m["FPR"] <= 0.20 + 1e-12)
            macro_rows.append({
                "dataset": dname,
                "n": n,
                "method": vname,
                "early_rejection": vname.startswith("ConfCascade"),
                "ood_guard": vname == "ConfCascade-Probe (CP)",
                "dual_fusion": vname != "LayerProbe (CP)",
                "llm_eval_rate": round(float(np.mean([m["llm_eval_rate"] for m in mlist])), 6),
                "llm_eval_count": int(mlist[0]["llm_eval_count"]),
                "Retention": round(float(np.mean([m["Retention"] for m in mlist])), 6),
                "FPR": round(float(np.mean([m["FPR"] for m in mlist])), 6),
                "Precision": round(float(np.mean([m["Precision"] for m in mlist])), 6),
                "F1": round(float(np.mean([m["F1"] for m in mlist])), 6),
                "AUROC": round(float(np.mean([m["AUROC"] for m in mlist])), 6),
                "PR_AUC": round(float(np.mean([m["PR_AUC"] for m in mlist])), 6),
                "pAUC_std": round(float(np.mean([m["pAUC_std"] for m in mlist])), 6),
                "fpr_le_20_count": f"{fpr_pass}/6",
                "total_binary_diffs_vs_ccp_6bb": sum(m["binary_diffs_vs_ccp"] for m in mlist),
            })

        noood_m = next(r for r in macro_rows if r["dataset"] == dname and r["method"] == "ConfCascade-Probe w/o OOD (CP, fixed thr)")
        ccp_m = next(r for r in macro_rows if r["dataset"] == dname and r["method"] == "ConfCascade-Probe (CP)")
        ood_rows.append({
            "dataset": dname,
            "n": n,
            "n_positives": int(y.sum()),
            "ood_flagged_count": int(ood_flag.sum()),
            "ood_flagged_rate": round(float(ood_flag.mean()), 6),
            "orig_early_reject_count": int(er_orig.sum()),
            "orig_early_reject_pos_loss": int((er_orig & (y == 1)).sum()),
            "without_ood_early_reject_count": int(er_noood.sum()),
            "without_ood_early_reject_pos_loss": int((er_noood & (y == 1)).sum()),
            "additional_escalations_by_ood": int(ood_changed.sum()),
            "positives_among_ood_escalations": int((ood_changed & (y == 1)).sum()),
            "positives_rescued_6bb_sum": ds_pos_rescued,
            "binary_decision_changes_6bb_sum": ds_bin_diff_noood,
            "orig_ccp_AUROC": ccp_m["AUROC"],
            "without_ood_AUROC": noood_m["AUROC"],
            "orig_ccp_F1": ccp_m["F1"],
            "without_ood_F1": noood_m["F1"],
            "orig_ccp_Retention": ccp_m["Retention"],
            "without_ood_Retention": noood_m["Retention"],
            "orig_ccp_FPR": ccp_m["FPR"],
            "without_ood_FPR": noood_m["FPR"],
        })

    audit = {
        "max_score_reconstruction_diff": max_recon_diff,
        "total_decisions_compared": total_compared,
        "total_binary_diffs_full_vs_ccp": total_bin_diff_full,
        "total_binary_diffs_noood_vs_ccp": total_bin_diff_noood,
    }
    return macro_rows, ood_rows, audit


def recompute_long_input_sensitivity(repo_root: Path = REPO_ROOT) -> List[Dict[str, Any]]:
    cz = np.load(repo_root / "results/predictions/core_eval_temporal_predictions.npz", allow_pickle=False)
    ids = [str(x) for x in cz["eval__item_ids"]]
    y = cz["eval__y"].astype(np.int8)
    idx_1100 = ids.index("EA-CORE-1100")
    keep = np.ones(len(ids), dtype=bool)
    keep[idx_1100] = False

    rows = []
    for subset_name, mask in [("Full_Eval_564", np.ones(len(ids), dtype=bool)), ("Common_Subset_563", keep)]:
        ys = y[mask]
        for mlabel, mkey, cal in [
            ("Direct", "Direct", "none"),
            ("LayerProbe (Nom)", "LayerProbe", "Nom"),
            ("LayerProbe (CP)", "LayerProbe", "CP"),
            ("ConfCascade-Probe (Nom)", "ConfCascade_Probe", "Nom"),
            ("ConfCascade-Probe (CP)", "ConfCascade_Probe", "CP"),
        ]:
            per_bb = []
            for _, sbb in BACKBONES:
                sc = cz[f"eval__{sbb}__{mkey}__score"][mask]
                pk = f"eval__{sbb}__{mkey}__{cal}_pred" if cal != "none" else f"eval__{sbb}__{mkey}__pred"
                pr = cz[pk][mask]
                per_bb.append(compute_complete_stream_metrics(ys, pr, scores=sc, policy_type="fail_closed"))
            rows.append({
                "subset": subset_name,
                "n": int(mask.sum()),
                "method": mlabel,
                "Retention": round(float(np.mean([m["Retention"] for m in per_bb])), 6),
                "FPR": round(float(np.mean([m["FPR"] for m in per_bb])), 6),
                "F1": round(float(np.mean([m["F1"] for m in per_bb])), 6),
                "AUROC": round(float(np.mean([m["AUROC"] for m in per_bb])), 6),
                "PR_AUC": round(float(np.mean([m["PR_AUC"] for m in per_bb])), 6),
                "overall_score_coverage": round(float(np.mean([m["overall_score_coverage"] for m in per_bb])), 6),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce ConfCascade ablations, OOD analysis, and long-input sensitivity on CPU.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional directory to write recomputed CSVs.")
    args = parser.parse_args()

    macro_rows, ood_rows, audit = recompute_cascade_ablations()
    sens_rows = recompute_long_input_sensitivity()

    print("=== ConfCascade Component Ablations (6-Backbone Macro) ===")
    for r in macro_rows:
        print(
            f"  {r['dataset']:<22s} {r['method']:<42s} LLM={100*r['llm_eval_rate']:5.1f}% "
            f"Ret={100*r['Retention']:5.2f}% FPR={100*r['FPR']:5.2f}% F1={100*r['F1']:5.2f}% "
            f"AUC={r['AUROC']:.4f} diff={r['total_binary_diffs_vs_ccp_6bb']}"
        )
    print("\n=== OOD Guard Routing Analysis ===")
    for r in ood_rows:
        print(
            f"  {r['dataset']:<22s} OOD={r['ood_flagged_count']:2d} orig_ER={r['orig_early_reject_count']:3d} "
            f"noOOD_ER={r['without_ood_early_reject_count']:3d} add_esc={r['additional_escalations_by_ood']} "
            f"pos_rescued={r['positives_rescued_6bb_sum']}"
        )
    print("\n=== Audit ===")
    print(json.dumps(audit, indent=2))

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for fn, rs in [
            ("cascade_ablation.csv", macro_rows),
            ("ood_guard_analysis.csv", ood_rows),
            ("long_input_sensitivity.csv", sens_rows),
        ]:
            with (args.out_dir / fn).open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
                w.writeheader()
                w.writerows(rs)


if __name__ == "__main__":
    main()
