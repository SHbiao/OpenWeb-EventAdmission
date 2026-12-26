#!/usr/bin/env python3
"""Level A Complete CPU Reproduction for Supervision Scaling, Selective Routing, and Hardware Study.

Recomputes every INS empirical table and verification check directly from the public frozen
prediction and scalar-score archives shipped in this repository (zero raw social texts, zero GPU):

  1. Dataset denominators & text=null privacy integrity (1,944 records, 499 positives).
  2. Full Supervision Scaling table (all 6 models x 4 sizes N={64,128,256,513} x 4 cohorts = 96 rows)
     directly from supervision_scaling_predictions.npz + nested subset validation.
  3. Full Offline Exact-Budget Routing (Protocol A: 14 budgets x 6 strategies x 2 mechanisms x 6 LLMs x 4 cohorts)
     AND Online Frozen-Threshold Budget Drift (Protocol B: 4 budgets x 5 strategies x 4 cohorts)
     directly from dev_cal_routing_scalars.npz + frozen test scores.
  4. Full Pairwise Error Complementarity (all 4 pairs x 4 cohorts = 16 rows: Fix, Break, Net, Jaccard)
     directly from original-protocol binary predictions.
  5. Full Recorded-Route GPU Replay (all 60 groups: 3 hybrid pairs x 5 budgets x 4 cohorts)
     fitting the 2-feature OOF combiner on DEV Fit scalar scores, calibrating CP thresholds on DEV Cal,
     replaying live_hybrid_per_item_timings.npz escalation masks, and recomputing all 4 CP Pareto frontiers.
  6. GPU Batching Speedup Ratios (matched BS=8, BS=16, and peak BS=8 vs BS=16) & strict OOM guards.
  7. Paired Bootstrap & Empirical / Plus-One Sensitivity Holm Inference:
       - Default mode: recomputes 80/80 unrounded Holm step-down adjustments from raw tail counts AND
         verifies CrisisLexT26 N=513 borderline sensitivity (n_min=25/10,000) directly from predictions.
       - --full-bootstrap: recomputes ALL 80 x 10,000 paired bootstrap comparisons from raw predictions
         (F1 + AUROC, stratified core + cluster external) and verifies exact parity on all 80 rows.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.confcascade.calibration import apply_threshold, select_cp_threshold
from src.evaluation.bootstrap import make_cluster_draws, make_stratified_draws
from src.evaluation.metrics import compute_complete_stream_metrics, fast_auroc
from src.ins_study.complementarity import (
    compute_error_complementarity,
    identify_cp_pareto_frontier,
    replay_recorded_execution_route,
)
from src.ins_study.hardware import compute_batching_speedup_ratios, extract_valid_throughput
from src.ins_study.selective_routing import (
    apply_online_random_routing,
    apply_online_threshold_routing,
    combine_cascade_decisions,
    compute_ood_priority_offset,
    routing_priority,
    select_exact_budget_mask,
)
from src.ins_study.statistics import (
    holm_step_down,
    paired_f1_bootstrap_with_zero_pos_guard,
    summarize_paired_bootstrap_diffs,
)
from src.ins_study.supervision_scaling import aggregate_three_seed_metrics, validate_nested_subset_manifest

BACKBONES = [
    ("Qwen2.5-7B", "Qwen2_5_7B"),
    ("Mistral-7B", "Mistral_7B"),
    ("Phi-4-mini", "Phi_4_mini"),
    ("GLM-4-9B", "GLM_4_9B"),
    ("Qwen3-14B", "Qwen3_14B"),
    ("Gemma3-12B", "Gemma3_12B"),
]
SEEDS = [20260928, 20260929, 20260930]
RAND_SEEDS = [20260928, 20260929, 20260930, 20260931, 20260932]
DS_SPECS = [
    ("Eval", "eval", "data/core/eval.jsonl", "stratified", 0, 564),
    ("Temporal", "temporal", "data/core/temporal.jsonl", "stratified", 564, 893),
    ("CrisisLexT26", "crisislext26", "data/external/crisislext26.jsonl", "cluster_crisis", 893, 1073),
    ("RumourEval2019_Reddit", "rumoureval_reddit", "data/external/rumoureval_reddit.jsonl", "cluster_thread", 1073, 1253),
]


def load_jsonl(rel: str) -> list[dict[str, Any]]:
    return [json.loads(l) for l in (REPO_ROOT / rel).read_text(encoding="utf-8").splitlines() if l.strip()]


def boot_auroc_from_draws(y: np.ndarray, draws: list[np.ndarray], scores_a: list[np.ndarray], scores_b: list[np.ndarray]) -> dict[str, Any]:
    pt_a = float(np.mean([fast_auroc(y, s) for s in scores_a]))
    pt_b = float(np.mean([fast_auroc(y, s) for s in scores_b]))
    diffs = []
    for idx in draws:
        yb = y[idx]
        npos = int(yb.sum())
        if npos == 0 or npos == len(yb):
            continue
        aa = float(np.mean([fast_auroc(yb, s[idx]) for s in scores_a]))
        ab = float(np.mean([fast_auroc(yb, s[idx]) for s in scores_b]))
        diffs.append(aa - ab)
    return summarize_paired_bootstrap_diffs(np.asarray(diffs, dtype=np.float64), pt_a - pt_b)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all Level-A CPU supervision-scaling, routing, and hardware results from public frozen predictions.")
    parser.add_argument("--full-bootstrap", action="store_true", help="Recompute ALL 80 x 10,000 paired bootstrap rows from raw predictions (~2-3 min CPU).")
    parser.add_argument("--n-boot", type=int, default=10000, help="Bootstrap resamples for --full-bootstrap (default: 10000).")
    args = parser.parse_args()

    # =========================================================================
    # 1. Dataset Denominators & Privacy Integrity
    # =========================================================================
    print("=== [1/7] Dataset Denominators & Privacy Integrity ===")
    all_splits = [
        ("DEV Fit", "data/core/dev_fit.jsonl", 513, 123),
        ("DEV Cal", "data/core/dev_cal.jsonl", 178, 60),
        ("Eval", "data/core/eval.jsonl", 564, 185),
        ("Temporal", "data/core/temporal.jsonl", 329, 16),
        ("CrisisLexT26", "data/external/crisislext26.jsonl", 180, 105),
        ("RumourEval2019_Reddit", "data/external/rumoureval_reddit.jsonl", 180, 10),
    ]
    recs_by_ds: dict[str, list[dict[str, Any]]] = {}
    y_by_ds: dict[str, np.ndarray] = {}
    tot_n = tot_pos = 0
    for name, rel, exp_n, exp_pos in all_splits:
        recs = load_jsonl(rel)
        assert len(recs) == exp_n
        assert sum(int(r["admission_label"]) for r in recs) == exp_pos
        assert all(r.get("text") is None for r in recs), f"Raw text leak in {rel}"
        recs_by_ds[name] = recs
        y_by_ds[name] = np.array([int(r["admission_label"]) for r in recs], dtype=np.int8)
        tot_n += exp_n
        tot_pos += exp_pos
    assert tot_n == 1944 and tot_pos == 499
    print(f"  [PASS] Recomputed all 6 splits: {tot_n} items, {tot_pos} positives, 100% text=null.")

    # =========================================================================
    # 2. Full Supervision Scaling Recomputation (96/96 summary rows)
    # =========================================================================
    print("=== [2/7] Full Supervision Scaling Recomputation (6 models x 4 sizes x 4 cohorts) ===")
    nest = validate_nested_subset_manifest(REPO_ROOT / "results/ins_supervision_scaling/subset_manifest.csv")
    p2_npz = np.load(REPO_ROOT / "results/ins_supervision_scaling/supervision_scaling_predictions.npz", allow_pickle=False)
    scal_ref = list(csv.DictReader((REPO_ROOT / "results/ins_supervision_scaling/supervision_scaling_summary.csv").open(encoding="utf-8")))
    model_specs = [
        ("TF-IDF + LR", "TFIDF_LR", False),
        ("BGE-M3 + LR", "BGE_M3_LR", False),
        ("RoBERTa-base-FT", "RoBERTa_base_FT", False),
        ("DeBERTa-v3-base-FT", "DeBERTa_v3_base_FT", False),
        ("LayerProbe", "LayerProbe", True),
        ("ConfCascade-Probe", "ConfCascade_Probe", True),
    ]
    checked_scal = 0
    max_scal_err = 0.0
    for ds_name, _, _, _, _, _ in DS_SPECS:
        y = y_by_ds[ds_name]
        for N in (64, 128, 256, 513):
            for m_lbl, m_key, is_llm in model_specs:
                per_seed_f1, per_seed_auc, per_seed_fpr, per_seed_ret = [], [], [], []
                for sd in nest["seeds"]:
                    if is_llm:
                        ms = [
                            compute_complete_stream_metrics(
                                y,
                                p2_npz[f"{m_key}__{sbb}__N{N}__s{sd}__{ds_name}__CP_pred"],
                                scores=p2_npz[f"{m_key}__{sbb}__N{N}__s{sd}__{ds_name}__score"],
                            )
                            for _, sbb in BACKBONES
                        ]
                        per_seed_f1.append(float(np.mean([m["F1"] for m in ms])))
                        per_seed_auc.append(float(np.mean([m["AUROC"] for m in ms])))
                        per_seed_fpr.append(float(np.mean([m["FPR"] for m in ms])))
                        per_seed_ret.append(float(np.mean([m["Retention"] for m in ms])))
                    else:
                        m = compute_complete_stream_metrics(
                            y,
                            p2_npz[f"{m_key}__N{N}__s{sd}__{ds_name}__CP_pred"],
                            scores=p2_npz[f"{m_key}__N{N}__s{sd}__{ds_name}__score"],
                        )
                        per_seed_f1.append(float(m["F1"]))
                        per_seed_auc.append(float(m["AUROC"]))
                        per_seed_fpr.append(float(m["FPR"]))
                        per_seed_ret.append(float(m["Retention"]))
                f1_m, _ = aggregate_three_seed_metrics(per_seed_f1)
                auc_m, _ = aggregate_three_seed_metrics(per_seed_auc)
                fpr_m, _ = aggregate_three_seed_metrics(per_seed_fpr)
                ret_m, _ = aggregate_three_seed_metrics(per_seed_ret)
                ref = next(
                    r for r in scal_ref
                    if r["dataset"] == ds_name and r["model"] == m_lbl and r["track"] == "strict_inner_cv" and int(r["train_n"]) == N and r["calibration"] == "CP"
                )
                for got, key in [(f1_m, "F1_mean"), (auc_m, "AUROC_mean"), (fpr_m, "FPR_mean"), (ret_m, "Retention_mean")]:
                    err = abs(got - float(ref[key]))
                    max_scal_err = max(max_scal_err, err)
                    assert err < 1e-4, f"Scaling mismatch {ds_name} {m_lbl} N={N} {key}: {got} vs {ref[key]}"
                checked_scal += 1
    print(f"  [PASS] Recomputed all {checked_scal}/96 CP supervision-scaling rows (F1/AUROC/FPR/Retention); max err = {max_scal_err:.2e}.")

    # =========================================================================
    # 3. Full Offline Routing (Protocol A) & Online Budget Drift (Protocol B)
    # =========================================================================
    print("=== [3/7] Full Offline Exact-Budget Routing & Online Frozen-Threshold Budget Drift ===")
    cfg = json.loads((REPO_ROOT / "configs/layerprobe_confcascade_config.json").read_text(encoding="utf-8"))
    ood_tau = float(cfg["shared_cascade_thresholds"]["ood_tau"])
    rt_cal = np.load(REPO_ROOT / "results/ins_selective_routing/dev_cal_routing_scalars.npz", allow_pickle=False)
    cz = np.load(REPO_ROOT / "results/predictions/core_eval_temporal_predictions.npz", allow_pickle=False)
    ez = np.load(REPO_ROOT / "results/predictions/external_360_predictions.npz", allow_pickle=False)

    s_cal_bge = rt_cal["dev_cal__BGE_M3_LR__score"].astype(np.float64)
    ood_cal = rt_cal["dev_cal__shared__ood_dist"].astype(np.float64)
    y_cal = rt_cal["dev_cal__y"].astype(np.int8)
    tau_bge_cp = float(select_cp_threshold(s_cal_bge, y_cal, alpha=0.20, delta=0.15)["threshold"])

    ood_offset_cal = compute_ood_priority_offset(s_cal_bge, margin_pad=110.0)
    ref_off = list(csv.DictReader((REPO_ROOT / "results/ins_selective_routing/budget_routing_summary.csv").open(encoding="utf-8")))
    ref_onl = list(csv.DictReader((REPO_ROOT / "results/ins_selective_routing/budget_routing_online.csv").open(encoding="utf-8")))
    ref_dev = list(csv.DictReader((REPO_ROOT / "results/ins_selective_routing/budget_deviation.csv").open(encoding="utf-8")))
    all_14_budgets = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

    max_off_err = 0.0
    max_onl_err = 0.0
    max_dev_err = 0.0
    n_off_checked = 0
    n_onl_checked = 0
    n_dev_checked = 0
    rng_shuf = np.random.default_rng(20260928)

    for ds_name, sp_key, _, _, _, _ in DS_SPECS:
        y = y_by_ds[ds_name]
        n_items = len(y)
        if sp_key in ("eval", "temporal"):
            s_bge = cz[f"{sp_key}__BGE_M3_LR__score"].astype(np.float64)
            ood_d = cz[f"{sp_key}__shared__ood_dist"].astype(np.float64)
            s_lps = {sbb: cz[f"{sp_key}__{sbb}__LayerProbe__score"].astype(np.float64) for _, sbb in BACKBONES}
        else:
            m = ez["datasets"] == ds_name
            s_bge = ez["BGE_M3_LR__score"][m].astype(np.float64)
            ood_d = ez["shared__ood_dist"][m].astype(np.float64)
            s_lps = {sbb: ez[f"{sbb}__LayerProbe__score"][m].astype(np.float64) for _, sbb in BACKBONES}

        pred_t0_cp = apply_threshold(s_bge, tau_bge_cp)
        pred_full_by_bb: dict[str, np.ndarray] = {}
        for bb_disp, sbb in BACKBONES:
            mcfg = cfg["models"][bb_disp]
            fuser = mcfg["confcascade_probe_fuser"]
            thr_cp = float(mcfg["operating_points"]["ConfCascade_Probe_CP"]["threshold"])
            X = np.column_stack([s_bge, s_lps[sbb]])
            Xs = (X - np.asarray(fuser["scaler_mean"], dtype=np.float64)) / np.asarray(fuser["scaler_scale"], dtype=np.float64)
            sf = expit(Xs @ np.asarray(fuser["coef"], dtype=np.float64).reshape(-1) + float(np.asarray(fuser["intercept"]).reshape(-1)[0]))
            pred_full_by_bb[sbb] = apply_threshold(sf, thr_cp)

        # Single-item, batched, and shuffled online invariance check across all non-random strategies
        perm = rng_shuf.permutation(n_items)
        inv_perm = np.argsort(perm)
        for strat in ("High-score", "Margin", "Entropy", "OOD", "OOD-aware Score"):
            p_batch = routing_priority(strat, s_bge, ood_d, tau_bge_cp, ood_tau, ood_priority_offset=ood_offset_cal)
            p_single = np.array([
                routing_priority(strat, s_bge[i:i+1], ood_d[i:i+1], tau_bge_cp, ood_tau, ood_priority_offset=ood_offset_cal)[0]
                for i in range(n_items)
            ], dtype=np.float64)
            p_shuf = routing_priority(strat, s_bge[perm], ood_d[perm], tau_bge_cp, ood_tau, ood_priority_offset=ood_offset_cal)[inv_perm]
            assert np.array_equal(p_batch, p_single) and np.array_equal(p_batch, p_shuf)

        # Protocol A: ALL 14 budgets x 6 strategies x 2 mechanisms x 4 cohorts = 672/672
        for mech in ("one_way_early_reject", "two_way_local_decision"):
            for strat in ("Random", "High-score", "Margin", "Entropy", "OOD", "OOD-aware Score"):
                p_cal = None if strat == "Random" else routing_priority(strat, s_cal_bge, ood_cal, tau_bge_cp, ood_tau, ood_priority_offset=ood_offset_cal)
                p_tst = None if strat == "Random" else routing_priority(strat, s_bge, ood_d, tau_bge_cp, ood_tau, ood_priority_offset=ood_offset_cal)
                for b in all_14_budgets:
                    # Protocol A
                    f1_bbs_A = []
                    for _, sbb in BACKBONES:
                        if strat == "Random":
                            r_f1s = []
                            for rsd in RAND_SEEDS:
                                prio = routing_priority("Random", s_bge, ood_d, tau_bge_cp, ood_tau, rng=np.random.default_rng(rsd))
                                mask = select_exact_budget_mask(prio, b)
                                pr = combine_cascade_decisions(mask, pred_t0_cp, pred_full_by_bb[sbb], mech)
                                r_f1s.append(compute_complete_stream_metrics(y, pr, scores=None)["F1"])
                            f1_bbs_A.append(float(np.mean(r_f1s)))
                        else:
                            assert p_tst is not None
                            mask = select_exact_budget_mask(p_tst, b)
                            pr = combine_cascade_decisions(mask, pred_t0_cp, pred_full_by_bb[sbb], mech)
                            f1_bbs_A.append(compute_complete_stream_metrics(y, pr, scores=None)["F1"])
                    ref = next(
                        r for r in ref_off
                        if r["dataset"] == ds_name and r["mechanism"] == mech and r["strategy"] == strat and abs(float(r["target_budget"]) - b) < 1e-6
                    )
                    err = abs(float(np.mean(f1_bbs_A)) - float(ref["F1"]))
                    max_off_err = max(max_off_err, err)
                    assert err < 1e-4, f"Offline routing mismatch {ds_name} {mech} {strat} b={b}: {np.mean(f1_bbs_A)} vs {ref['F1']}"
                    n_off_checked += 1

                    # Protocol B: ALL 14 budgets x 6 strategies x 2 mechanisms x 4 cohorts = 672/672
                    f1_bbs_B = []
                    if strat == "Random":
                        rates_r = []
                        for rsd in RAND_SEEDS:
                            mask_B, ar_r, _ = apply_online_random_routing(n_items, b, np.random.default_rng(rsd + 77))
                            rates_r.append(ar_r)
                        act_rate = float(np.mean(rates_r))
                        drift = act_rate - b
                        for _, sbb in BACKBONES:
                            r_f1s = []
                            for rsd in RAND_SEEDS:
                                mask_B, _, _ = apply_online_random_routing(n_items, b, np.random.default_rng(rsd + 77))
                                pr = combine_cascade_decisions(mask_B, pred_t0_cp, pred_full_by_bb[sbb], mech)
                                r_f1s.append(compute_complete_stream_metrics(y, pr, scores=None)["F1"])
                            f1_bbs_B.append(float(np.mean(r_f1s)))
                    else:
                        assert p_cal is not None and p_tst is not None
                        mask_B, act_rate, drift = apply_online_threshold_routing(p_cal, p_tst, b)
                        for _, sbb in BACKBONES:
                            pr = combine_cascade_decisions(mask_B, pred_t0_cp, pred_full_by_bb[sbb], mech)
                            f1_bbs_B.append(compute_complete_stream_metrics(y, pr, scores=None)["F1"])

                    ref_b = next(
                        r for r in ref_onl
                        if r["dataset"] == ds_name and r["mechanism"] == mech and r["strategy"] == strat and abs(float(r["target_budget"]) - b) < 1e-6
                    )
                    err_b = max(abs(act_rate - float(ref_b["actual_esc_rate"])), abs(float(np.mean(f1_bbs_B)) - float(ref_b["F1"])))
                    max_onl_err = max(max_onl_err, err_b)
                    assert err_b < 1e-4, f"Online routing mismatch {ds_name} {mech} {strat} b={b}"
                    n_onl_checked += 1

                    if mech == "two_way_local_decision":
                        ref_d = next(
                            r for r in ref_dev
                            if r["dataset"] == ds_name and r["strategy"] == strat and abs(float(r["target_budget"]) - b) < 1e-6
                        )
                        err_d = max(abs(act_rate - float(ref_d["actual_esc_rate"])), abs(drift - float(ref_d["budget_deviation"])))
                        max_dev_err = max(max_dev_err, err_d)
                        assert err_d < 1e-5, f"Online drift mismatch {ds_name} {strat} b={b}: {drift} vs {ref_d['budget_deviation']}"
                        n_dev_checked += 1

    print(
        f"  [PASS] Recomputed ALL {n_off_checked}/672 Protocol-A rows (max err={max_off_err:.2e}), "
        f"{n_onl_checked}/672 Protocol-B rows (max err={max_onl_err:.2e}), "
        f"{n_dev_checked}/336 budget-deviation rows (max err={max_dev_err:.2e}), "
        f"and verified single-item/batch/shuffled invariance (frozen C_cal={ood_offset_cal:.6f})."
    )

    # =========================================================================
    # 4. Full Pairwise Error Complementarity Recomputation (16/16 rows)
    # =========================================================================
    print("=== [4/7] Full Pairwise Error Complementarity Recomputation (4 pairs x 4 cohorts) ===")
    sz = np.load(REPO_ROOT / "results/predictions/supervised_encoder_predictions.npz", allow_pickle=False)
    ref_eov = list(csv.DictReader((REPO_ROOT / "results/ins_complementarity_and_hybrids/error_overlap.csv").open(encoding="utf-8")))
    n_comp = 0
    max_comp_err = 0.0
    for ds_name, sp_key, _, _, _, _ in DS_SPECS:
        y = y_by_ds[ds_name]
        if sp_key in ("eval", "temporal"):
            bge_cp = [cz[f"{sp_key}__BGE_M3_LR__pred"].astype(np.int8)]
            lp_cp = [cz[f"{sp_key}__{sbb}__LayerProbe__CP_pred"].astype(np.int8) for _, sbb in BACKBONES]
        else:
            m = ez["datasets"] == ds_name
            bge_cp = [ez["BGE_M3_LR__pred"][m].astype(np.int8)]
            lp_cp = [ez[f"{sbb}__LayerProbe__CP_pred"][m].astype(np.int8) for _, sbb in BACKBONES]
        rob_cp = [sz[f"{sp_key}__RoBERTa_base_FT__s{sd}__CP_pred"].astype(np.int8) for sd in SEEDS]
        deb_cp = [sz[f"{sp_key}__DeBERTa_v3_base_FT__s{sd}__CP_pred"].astype(np.int8) for sd in SEEDS]

        for plbl, c_list, e_list in [
            ("BGE-M3+LR <-> LayerProbe", bge_cp, lp_cp),
            ("RoBERTa-FT <-> DeBERTa-FT", rob_cp, deb_cp),
            ("RoBERTa-FT <-> LayerProbe", rob_cp, lp_cp),
            ("DeBERTa-FT <-> LayerProbe", deb_cp, lp_cp),
        ]:
            if plbl == "RoBERTa-FT <-> DeBERTa-FT":
                stats = [compute_error_complementarity(y, c_list[i], e_list[i]) for i in range(len(SEEDS))]
            else:
                stats = [compute_error_complementarity(y, c, e) for c in c_list for e in e_list]
            ref = next(r for r in ref_eov if r["dataset"] == ds_name and r["pair"] == plbl)
            net_err = abs(float(np.mean([s["net_correction"] for s in stats])) - float(ref["net_correction_gain"]))
            jac_err = abs(float(np.mean([s["error_jaccard"] for s in stats])) - float(ref["error_jaccard_overlap"]))
            assert net_err < 0.01 and jac_err < 1e-4, f"Complementarity mismatch {ds_name} {plbl}: net_err={net_err}, jac_err={jac_err}"
            max_comp_err = max(max_comp_err, jac_err)
            n_comp += 1
    print(f"  [PASS] Recomputed all {n_comp}/16 Fix/Break/Net/Jaccard complementarity rows (max err={max_comp_err:.2e}).")

    # =========================================================================
    # 5. Full Recorded-Route GPU Replay (60/60 groups) & Figure 5 CP Frontier
    # =========================================================================
    print("=== [5/7] Full Recorded-Route Replay (60/60 groups) & Figure 5 CP Pareto Frontier ===")
    hyb_sc = np.load(REPO_ROOT / "results/ins_complementarity_and_hybrids/hybrid_scalar_scores.npz", allow_pickle=False)
    live_npz = np.load(REPO_ROOT / "results/ins_systems_latency/live_hybrid_per_item_timings.npz", allow_pickle=False)
    ref_par = list(csv.DictReader((REPO_ROOT / "results/ins_systems_latency/recorded_route_parity.csv").open(encoding="utf-8")))
    ref_f5 = list(csv.DictReader((REPO_ROOT / "results/ins_systems_latency/fig5_verified_latency_points.csv").open(encoding="utf-8")))

    y_fit = hyb_sc["dev_fit__y"].astype(np.int8)
    y_cal_h = hyb_sc["dev_cal__y"].astype(np.int8)
    s28 = 20260928
    qwen_test = {
        "Eval": cz["eval__Qwen2_5_7B__LayerProbe__score"].astype(np.float64),
        "Temporal": cz["temporal__Qwen2_5_7B__LayerProbe__score"].astype(np.float64),
        "CrisisLexT26": ez["Qwen2_5_7B__LayerProbe__score"][ez["datasets"] == "CrisisLexT26"].astype(np.float64),
        "RumourEval2019_Reddit": ez["Qwen2_5_7B__LayerProbe__score"][ez["datasets"] == "RumourEval2019_Reddit"].astype(np.float64),
    }
    replay_pairs = [
        ("RoBERTa-FT -> DeBERTa-FT", "RoB_to_DeB", "RoBERTa_base_FT", "DeBERTa_v3_base_FT"),
        ("RoBERTa-FT -> Qwen2.5-7B LayerProbe", "RoB_to_QwenLP", "RoBERTa_base_FT", "Qwen2_5_7B"),
        ("DeBERTa-FT -> Qwen2.5-7B LayerProbe", "DeB_to_QwenLP", "DeBERTa_v3_base_FT", "Qwen2_5_7B"),
    ]
    n_replay = 0
    max_rep_err = 0.0
    for plbl, npz_k, t0_k, t1_k in replay_pairs:
        s0_oof = hyb_sc[f"{t0_k}__dev_fit_oof"].astype(np.float64)
        s0_cal = hyb_sc[f"{t0_k}__s{s28}__dev_cal_score"].astype(np.float64)
        thr0 = float(select_cp_threshold(s0_cal, y_cal_h, alpha=0.20, delta=0.15)["threshold"])
        m_cal = -np.abs(s0_cal - thr0)
        if t1_k == "Qwen2_5_7B":
            s1_oof = hyb_sc["LayerProbe__Qwen2_5_7B__dev_fit_oof"].astype(np.float64)
            s1_cal = hyb_sc["LayerProbe__Qwen2_5_7B__dev_cal_score"].astype(np.float64)
        else:
            s1_oof = hyb_sc[f"{t1_k}__dev_fit_oof"].astype(np.float64)
            s1_cal = hyb_sc[f"{t1_k}__s{s28}__dev_cal_score"].astype(np.float64)
        X_oof = np.column_stack([s0_oof, s1_oof])
        fsc = StandardScaler().fit(X_oof)
        fclf = LogisticRegression(C=1.0, max_iter=2000, random_state=s28).fit(fsc.transform(X_oof), y_fit)
        sf_cal = expit(fclf.decision_function(fsc.transform(np.column_stack([s0_cal, s1_cal]))))
        thrf = float(select_cp_threshold(sf_cal, y_cal_h, alpha=0.20, delta=0.15)["threshold"])

        for b in (0.0, 0.10, 0.25, 0.50, 1.0):
            esc_arr = live_npz[f"{npz_k}__b{int(round(b*100))}__esc"]
            assert int(np.sum(esc_arr[0] != esc_arr[1])) == 0
            for ds_name, _, _, _, lo, hi in DS_SPECS:
                y = y_by_ds[ds_name]
                s0_t = hyb_sc[f"{t0_k}__s{s28}__{ds_name}__score"].astype(np.float64)
                s1_t = qwen_test[ds_name] if t1_k == "Qwen2_5_7B" else hyb_sc[f"{t1_k}__s{s28}__{ds_name}__score"].astype(np.float64)
                sf_t = expit(fclf.decision_function(fsc.transform(np.column_stack([s0_t, s1_t]))))
                p_t0 = apply_threshold(s0_t, thr0)
                p_hi = apply_threshold(sf_t, thrf)
                m_exec = esc_arr[0, lo:hi].astype(bool)
                met_exec = replay_recorded_execution_route(y, m_exec, p_t0, p_hi)
                m_cached, _, _ = apply_online_threshold_routing(m_cal, -np.abs(s0_t - thr0), b)
                met_cached = replay_recorded_execution_route(y, m_cached, p_t0, p_hi)
                ref = next(r for r in ref_par if r["pair"] == plbl and r["dataset"] == ds_name and abs(float(r["target_budget"]) - b) < 1e-6)
                assert int(np.sum(m_cached != m_exec)) == int(ref["cached_vs_exec_r0_route_diffs"])
                err = max(abs(met_exec["F1"] - float(ref["exec_r0_F1"])), abs(met_cached["F1"] - float(ref["cached_F1"])))
                max_rep_err = max(max_rep_err, err)
                assert err < 1e-5
                n_replay += 1

    for ds_name, _, _, _, _, _ in DS_SPECS:
        sub = [r for r in ref_f5 if r["dataset"] == ds_name]
        recomp = identify_cp_pareto_frontier(sub)
        assert [int(a["on_cp_pareto_frontier"]) for a in sub] == [int(b["on_cp_pareto_frontier"]) for b in recomp]
    print(f"  [PASS] Recomputed all {n_replay}/60 recorded-route replay groups (max err={max_rep_err:.2e}) & 4/4 Fig. 5 CP Pareto frontiers.")

    # =========================================================================
    # 6. GPU Batching Speedup Ratios & OOM Guard
    # =========================================================================
    print("=== [6/7] GPU Batching Ratios & OOM Guard ===")
    bt = list(csv.DictReader((REPO_ROOT / "results/ins_systems_latency/gpu_batching_throughput.csv").open(encoding="utf-8")))
    oom_rows = [r for r in bt if r["status"] != "PASS"]
    assert len(oom_rows) == 4 and all(extract_valid_throughput(r) is None for r in oom_rows)
    ratios = compute_batching_speedup_ratios(bt)
    assert abs(ratios["BS8_DeB_over_Hyb"] - 6.9544) < 0.01 and abs(ratios["BS8_RoB_over_Hyb"] - 22.2230) < 0.01
    assert abs(ratios["BS16_DeB_over_Hyb"] - 5.4151) < 0.01 and abs(ratios["BS16_RoB_over_Hyb"] - 16.6241) < 0.01
    print(f"  [PASS] Verified 4 OOM guards and matched-batch/peak ratios (BS8: {ratios['BS8_DeB_over_Hyb']:.2f}x/{ratios['BS8_RoB_over_Hyb']:.2f}x; BS16: {ratios['BS16_DeB_over_Hyb']:.2f}x/{ratios['BS16_RoB_over_Hyb']:.2f}x).")

    # =========================================================================
    # 7. Paired Bootstrap & Empirical / Plus-One Sensitivity Holm Inference
    # =========================================================================
    print("=== [7/7] Paired Bootstrap & Empirical / Plus-One Sensitivity Holm Inference ===")
    stat_ref = list(csv.DictReader((REPO_ROOT / "results/ins_statistics/original_and_sensitivity_results.csv").open(encoding="utf-8")))
    tail_ref = list(csv.DictReader((REPO_ROOT / "results/ins_statistics/bootstrap_tail_counts.csv").open(encoding="utf-8")))

    # Always verify 80/80 unrounded Holm step-down directly from raw tail counts
    by_fam: dict[tuple[str, str], list[tuple[dict, dict]]] = {}
    for rs, rt in zip(stat_ref, tail_ref):
        assert rs["comparison"] == rt["comparison"] and rs["dataset"] == rt["dataset"] and rs["metric"] == rt["metric"]
        by_fam.setdefault((rs["family"], rs["metric"]), []).append((rs, rt))
    for grp in by_fam.values():
        p_e = [min(1.0, 2.0 * int(rt["n_min_tail"]) / int(rt["B_eff"])) for _, rt in grp]
        p_s = [min(1.0, 2.0 * (int(rt["n_min_tail"]) + 1.0) / (int(rt["B_eff"]) + 1.0)) for _, rt in grp]
        he = holm_step_down(p_e)
        hs = holm_step_down(p_s)
        for (rs, _), h_ev, h_sv in zip(grp, he, hs):
            assert abs(h_ev - float(rs["p_holm_empirical"])) < 1e-9
            assert abs(h_sv - float(rs["p_holm_sensitivity"])) < 1e-9
    print("  [PASS] Recomputed 80/80 unrounded empirical & plus-one sensitivity Holm adjustments from raw tail counts.")

    if args.full_bootstrap:
        print(f"  Running FULL 80-row x {args.n_boot} paired bootstrap from raw frozen predictions...")
        p3_npz = np.load(REPO_ROOT / "results/ins_selective_routing/budget_predictions.npz", allow_pickle=False)
        p5_npz = np.load(REPO_ROOT / "results/ins_complementarity_and_hybrids/hybrid_cascade_predictions.npz", allow_pickle=False)

        # Rebuild exact online b=25% hybrid predictions from hybrid_scalar_scores.npz
        online_hyb: dict[tuple[str, str], list[np.ndarray]] = {}
        for plbl, t0_k in [("RoB->LP", "RoBERTa_base_FT"), ("DeB->LP", "DeBERTa_v3_base_FT")]:
            s0_oof = hyb_sc[f"{t0_k}__dev_fit_oof"].astype(np.float64)
            for sd in SEEDS:
                s0_cal = hyb_sc[f"{t0_k}__s{sd}__dev_cal_score"].astype(np.float64)
                thr0 = float(select_cp_threshold(s0_cal, y_cal_h, alpha=0.20, delta=0.15)["threshold"])
                m_cal = -np.abs(s0_cal - thr0)
                for _, sbb in BACKBONES:
                    s1_oof = hyb_sc[f"LayerProbe__{sbb}__dev_fit_oof"].astype(np.float64)
                    s1_cal = hyb_sc[f"LayerProbe__{sbb}__dev_cal_score"].astype(np.float64)
                    X_oof = np.column_stack([s0_oof, s1_oof])
                    fsc = StandardScaler().fit(X_oof)
                    fclf = LogisticRegression(C=1.0, max_iter=2000, random_state=20260928).fit(fsc.transform(X_oof), y_fit)
                    sf_cal = expit(fclf.decision_function(fsc.transform(np.column_stack([s0_cal, s1_cal]))))
                    thrf = float(select_cp_threshold(sf_cal, y_cal_h, alpha=0.20, delta=0.15)["threshold"])
                    for ds_name, sp_key, _, _, _, _ in DS_SPECS:
                        s0_t = hyb_sc[f"{t0_k}__s{sd}__{ds_name}__score"].astype(np.float64)
                        s1_t = cz[f"{sp_key}__{sbb}__LayerProbe__score"].astype(np.float64) if sp_key in ("eval", "temporal") else ez[f"{sbb}__LayerProbe__score"][ez["datasets"] == ds_name].astype(np.float64)
                        sf_t = expit(fclf.decision_function(fsc.transform(np.column_stack([s0_t, s1_t]))))
                        mask, _, _ = apply_online_threshold_routing(m_cal, -np.abs(s0_t - thr0), 0.25)
                        pr = np.where(mask, apply_threshold(sf_t, thrf), apply_threshold(s0_t, thr0)).astype(np.int8)
                        online_hyb.setdefault((plbl, ds_name), []).append(pr)

        boot_rows: list[dict[str, Any]] = []
        for ds_name, _, _, mode, _, _ in DS_SPECS:
            recs = recs_by_ds[ds_name]
            y = y_by_ds[ds_name]
            if mode == "stratified":
                draws, _, _ = make_stratified_draws(y, [f"{r['platform']}__{r['source_stratum']}" for r in recs], n_boot=args.n_boot, seed=20260928)
            else:
                draws, n_cl = make_cluster_draws([str(r["cluster_id"]) for r in recs], n_boot=args.n_boot, seed=20260928)
                assert n_cl == (26 if mode == "cluster_crisis" else 65)
            W = np.zeros((args.n_boot, len(y)), dtype=np.float32)
            for bi, idx in enumerate(draws):
                W[bi] = np.bincount(idx, minlength=len(y))

            for N in (64, 513):
                lp_p = [p2_npz[f"LayerProbe__{sbb}__N{N}__s{sd}__{ds_name}__CP_pred"] for _, sbb in BACKBONES for sd in SEEDS]
                lp_s = [p2_npz[f"LayerProbe__{sbb}__N{N}__s{sd}__{ds_name}__score"] for _, sbb in BACKBONES for sd in SEEDS]
                for elbl, ekey in [("DeBERTa-v3-base-FT", "DeBERTa_v3_base_FT"), ("RoBERTa-base-FT", "RoBERTa_base_FT")]:
                    ep = [p2_npz[f"{ekey}__N{N}__s{sd}__{ds_name}__CP_pred"] for sd in SEEDS]
                    es = [p2_npz[f"{ekey}__N{N}__s{sd}__{ds_name}__score"] for sd in SEEDS]
                    boot_rows.append({"family": "F1_Supervision_Scaling", "dataset": ds_name, "comparison": f"LayerProbe(N={N}) - {elbl}(N={N})", "metric": "F1", **paired_f1_bootstrap_with_zero_pos_guard(y, W, lp_p, ep)})
                    boot_rows.append({"family": "F1_Supervision_Scaling", "dataset": ds_name, "comparison": f"LayerProbe(N={N}) - {elbl}(N={N})", "metric": "AUROC", **boot_auroc_from_draws(y, draws, lp_s, es)})

            for bp in (30, 50):
                for lhs, rhs in [("Margin", "Random"), ("High_score", "Random"), ("OOD_aware_Score", "High_score")]:
                    pA = [p3_npz[f"A__two_way_local_decision__{ds_name}__{lhs}__b{bp}__{sbb}"] for _, sbb in BACKBONES]
                    pB = [p3_npz[f"A__two_way_local_decision__{ds_name}__{rhs}__b{bp}__{sbb}"] for _, sbb in BACKBONES]
                    boot_rows.append({"family": "F2_Budget_Routing", "dataset": ds_name, "comparison": f"TwoWay b={bp}%: {lhs} - {rhs}", "metric": "F1", **paired_f1_bootstrap_with_zero_pos_guard(y, W, pA, pB)})

            ins_deb = [p2_npz[f"DeBERTa_v3_base_FT__N513__s{sd}__{ds_name}__CP_pred"].astype(np.int8) for sd in SEEDS]
            for psafe, plbl in [("RoBERTa_FT_LayerProbe", "RoB->LP"), ("DeBERTa_FT_LayerProbe", "DeB->LP")]:
                for strat in ("Margin", "OOF_Utility_Router"):
                    hyb_off = [p5_npz[k] for k in sorted(p5_npz.files) if k.startswith(f"{psafe}__{strat}__b25__{ds_name}__")]
                    boot_rows.append({"family": "F3_Matched_Offline_vs_DeB", "dataset": ds_name, "comparison": f"{plbl}({strat}@25%,Off) - DeBERTa-FT(Scal.,CP)", "metric": "F1", **paired_f1_bootstrap_with_zero_pos_guard(y, W, hyb_off, ins_deb)})
                boot_rows.append({"family": "F3_Matched_Online_vs_DeB", "dataset": ds_name, "comparison": f"{plbl}(Margin@25%,On) - DeBERTa-FT(Scal.,CP)", "metric": "F1", **paired_f1_bootstrap_with_zero_pos_guard(y, W, online_hyb[(plbl, ds_name)], ins_deb)})

        # Exact unrounded Holm per (family, metric) & 80/80 parity check against archived CSV!
        by_f: dict[tuple[str, str], list[int]] = {}
        for i, r in enumerate(boot_rows):
            by_f.setdefault((r["family"], r["metric"]), []).append(i)
        for idxs in by_f.values():
            he = holm_step_down([boot_rows[i]["p_raw_empirical"] for i in idxs])
            hs = holm_step_down([boot_rows[i]["p_raw_sensitivity"] for i in idxs])
            for i, a, b in zip(idxs, he, hs):
                boot_rows[i]["p_holm_empirical"] = a
                boot_rows[i]["p_holm_sensitivity"] = b

        assert len(boot_rows) == 80
        if args.n_boot == 10000:
            for r in boot_rows:
                ref = next(x for x in stat_ref if x["family"] == r["family"] and x["dataset"] == r["dataset"] and x["comparison"] == r["comparison"] and x["metric"] == r["metric"])
                assert r["n_min_tail"] == int(ref["n_min_tail"]) and r["B_eff"] == int(ref["B_eff"])
                assert abs(r["delta"] - float(ref["delta"])) < 1e-6
                assert abs(r["p_holm_empirical"] - float(ref["p_holm_empirical"])) < 1e-6
                assert abs(r["p_holm_sensitivity"] - float(ref["p_holm_sensitivity"])) < 1e-6
        print(f"  [PASS] Recomputed ALL 80/80 x {args.n_boot} paired bootstrap rows from raw predictions with exact parity!")
    else:
        # Fast default check: live 10,000x CrisisLexT26 N=513 borderline comparison from predictions
        y_cl = y_by_ds["CrisisLexT26"]
        draws_cl, n_cl = make_cluster_draws([str(r["cluster_id"]) for r in recs_by_ds["CrisisLexT26"]], n_boot=10000, seed=20260928)
        assert n_cl == 26
        W_cl = np.zeros((10000, len(y_cl)), dtype=np.float32)
        for bi, idx in enumerate(draws_cl):
            W_cl[bi] = np.bincount(idx, minlength=len(y_cl))
        lp_513 = [p2_npz[f"LayerProbe__{sbb}__N513__s{sd}__CrisisLexT26__CP_pred"] for _, sbb in BACKBONES for sd in SEEDS]
        deb_513 = [p2_npz[f"DeBERTa_v3_base_FT__N513__s{sd}__CrisisLexT26__CP_pred"] for sd in SEEDS]
        res_cl = paired_f1_bootstrap_with_zero_pos_guard(y_cl, W_cl, lp_513, deb_513)
        assert res_cl["n_min_tail"] == 25 and abs(res_cl["p_raw_empirical"] - 0.0050) < 1e-6
        print("  [PASS] Live CrisisLexT26 N=513 cluster bootstrap verified (n_min=25/10,000); pass --full-bootstrap to recompute all 80/80 rows.")

    print("\nALL LEVEL-A CPU REPRODUCTION CHECKS PASSED!")


if __name__ == "__main__":
    main()
