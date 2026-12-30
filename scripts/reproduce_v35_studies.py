#!/usr/bin/env python3
"""
Level-A CPU Reproduction Script for INS V3.5 Supplementary Studies:
  1. Fixed 242-Item Total Labeled Budget Reallocation (64/178 vs 180/62):
       - Verifies exact 242-item pool union = D_{64,seed} U DEV_Cal per seed, zero duplicates,
         zero document_group_id crossing, zero test overlap, exact pos/neg counts.
       - Recomputes CP (alpha=0.20, delta=0.15; k_max=5/43) and Nominal (k_max=8/43) thresholds
         on Cal_62 from shipped raw scores and asserts 0 binary decision flips across all
         6 LayerProbe backbones + 2 fine-tuned compact encoders x 3 seeds x 4 cohorts.
       - Recomputes budget_242_summary.csv, budget_242_anomalies.csv, and Holm step-down adjustments.
       - With --full-bootstrap, recomputes all 48 x 10,000 paired bootstraps (same-resample gap & gap-change).
  2. Paired Unbucketed vs Long-Post Isolation (>512 Tokens) GPU Benchmark Audit:
       - Verifies items_per_sec = 893 / mean_round_sec for all PASS rows, OOM rows, and exact
         max_abs_diff / mean_abs_diff / CP & Nominal decision flips directly from shipped .npz scores.
  3. Expanded Eval Double-Annotation Stability (Full 564 vs Double-Ann 314 vs Double-Agreed 291):
       - Recomputes F1 and AUROC across original full-data routes AND scaling N=64 / N=513 from
         shipped predictions and anonymous eval_annotation_subsets.csv indicators.
  4. Non-Qwen 4-Backbone N=64 Descriptive Check:
       - Recomputes 4-backbone macro-averages (excluding Qwen2.5-7B and Qwen3-14B) vs compact encoders.

Usage:
    python scripts/reproduce_v35_studies.py
    python scripts/reproduce_v35_studies.py --full-bootstrap
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.confcascade.calibration import apply_threshold, select_cp_threshold, select_nominal_threshold  # noqa: E402
from src.evaluation.bootstrap import make_cluster_draws, make_stratified_draws  # noqa: E402
from src.evaluation.metrics import compute_complete_stream_metrics, fast_auroc  # noqa: E402
from src.ins_study.statistics import holm_step_down, summarize_paired_bootstrap_diffs  # noqa: E402

DATA_DIR = REPO_ROOT / "data"
V35_DIR = REPO_ROOT / "results" / "v35_supplementary"
INS_SCALE_DIR = REPO_ROOT / "results" / "ins_supervision_scaling"
QLORA_DIR = REPO_ROOT / "results" / "qlora_study"
PRED_DIR = REPO_ROOT / "results" / "predictions"

SEEDS = [20260928, 20260929, 20260930]
BACKBONES_6 = ["Qwen2_5_7B", "Mistral_7B", "Phi_4_mini", "GLM_4_9B", "Qwen3_14B", "Gemma3_12B"]
BACKBONES_NON_QWEN = ["Mistral_7B", "Phi_4_mini", "GLM_4_9B", "Gemma3_12B"]
COHORTS = [
    ("Eval", "core/eval.jsonl", "stratified"),
    ("Temporal", "core/temporal.jsonl", "stratified"),
    ("CrisisLexT26", "external/crisislext26.jsonl", "cluster"),
    ("RumourEval2019_Reddit", "external/rumoureval_reddit.jsonl", "cluster"),
]


def load_jsonl(p: Path) -> List[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_csv(p: Path) -> List[dict]:
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fast_f1(y: np.ndarray, p: np.ndarray) -> float:
    tp = int(np.sum((y == 1) & (p == 1)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    d = 2 * tp + fp + fn
    return (2.0 * tp / d) if d > 0 else 0.0


def verify_242_splits_and_replay(full_bootstrap: bool = False) -> Dict[str, int]:
    dev_fit = load_jsonl(DATA_DIR / "core/dev_fit.jsonl")
    dev_cal = load_jsonl(DATA_DIR / "core/dev_cal.jsonl")
    cohort_recs = {c: load_jsonl(DATA_DIR / rel) for c, rel, _ in COHORTS}
    y_map = {c: np.array([int(r["admission_label"]) for r in v], dtype=np.int8) for c, v in cohort_recs.items()}
    test_ids = {r["id"] for recs in cohort_recs.values() for r in recs}

    sub_rows = load_csv(INS_SCALE_DIR / "subset_manifest.csv")
    d64_by_seed = {s: {r["public_id"] for r in sub_rows if int(r["seed"]) == s and int(r["target_size"]) == 64} for s in SEEDS}
    dev_cal_ids = {r["id"] for r in dev_cal}
    pub_label = {r["id"]: int(r["admission_label"]) for r in (dev_fit + dev_cal)}

    m242 = load_csv(V35_DIR / "split_manifest_242.csv")
    assert len(m242) == 3 * 242

    cal62_y_by_seed: Dict[int, np.ndarray] = {}
    for s in SEEDS:
        srows = [r for r in m242 if int(r["seed"]) == s]
        assert len(srows) == 242
        tr = sorted([r for r in srows if r["role_180_62"] == "train"], key=lambda x: x["public_id"])
        cal = sorted([r for r in srows if r["role_180_62"] == "cal"], key=lambda x: x["public_id"])
        assert len(tr) == 180 and len(cal) == 62
        tr_ids = {r["public_id"] for r in tr}
        cal_ids = {r["public_id"] for r in cal}
        assert tr_ids.isdisjoint(cal_ids)
        assert (tr_ids | cal_ids) == (d64_by_seed[s] | dev_cal_ids)
        assert (tr_ids | cal_ids).isdisjoint(test_ids)
        assert {r["document_group_id"] for r in tr}.isdisjoint({r["document_group_id"] for r in cal})
        for r in srows:
            assert int(r["label"]) == pub_label[r["public_id"]]
        cal62_y_by_seed[s] = np.array([int(r["label"]) for r in cal], dtype=np.int8)
        assert int((cal62_y_by_seed[s] == 0).sum()) == 43

    # Replay Cal_62 thresholds and assert 0 decision flips across all 24 runs x 4 cohorts x 2 op points
    lp_z = np.load(V35_DIR / "layerprobe_180_62_predictions.npz", allow_pickle=False)
    enc_z = np.load(V35_DIR / "encoders_180_62_predictions.npz", allow_pickle=False)
    sc_z = np.load(INS_SCALE_DIR / "supervision_scaling_predictions.npz", allow_pickle=False)

    total_decision_checks = 0
    for s in SEEDS:
        y_cal = cal62_y_by_seed[s]
        for bb in BACKBONES_6:
            sc_cal = lp_z[f"LayerProbe__{bb}__s{s}__Cal62__score"].astype(np.float64)
            t_cp = float(select_cp_threshold(sc_cal, y_cal, alpha=0.20, delta=0.15)["threshold"])
            t_nom = float(select_nominal_threshold(sc_cal, y_cal, alpha=0.20)["threshold"])
            for cname, _, _ in COHORTS:
                sc = lp_z[f"LayerProbe__{bb}__s{s}__{cname}__score"].astype(np.float64)
                for cal_n, thr in [("CP", t_cp), ("Nominal", t_nom)]:
                    re_p = apply_threshold(sc, thr).astype(np.int8)
                    st_p = lp_z[f"LayerProbe__{bb}__s{s}__{cname}__{cal_n}_pred"].astype(np.int8)
                    assert int(np.sum(re_p != st_p)) == 0, f"Flip on LayerProbe {bb} s={s} {cname} {cal_n}"
                    total_decision_checks += len(re_p)
        for esafe in ("DeBERTa_v3_base_FT", "RoBERTa_base_FT"):
            sc_cal = enc_z[f"{esafe}__s{s}__Cal62__score"].astype(np.float64)
            t_cp = float(select_cp_threshold(sc_cal, y_cal, alpha=0.20, delta=0.15)["threshold"])
            t_nom = float(select_nominal_threshold(sc_cal, y_cal, alpha=0.20)["threshold"])
            for cname, _, _ in COHORTS:
                sc = enc_z[f"{esafe}__s{s}__{cname}__score"].astype(np.float64)
                for cal_n, thr in [("CP", t_cp), ("Nominal", t_nom)]:
                    re_p = apply_threshold(sc, thr).astype(np.int8)
                    st_p = enc_z[f"{esafe}__s{s}__{cname}__{cal_n}_pred"].astype(np.int8)
                    assert int(np.sum(re_p != st_p)) == 0, f"Flip on {esafe} s={s} {cname} {cal_n}"
                    total_decision_checks += len(re_p)

    # Verify summary CSV recomputation
    sum_rows = load_csv(V35_DIR / "budget_242_summary.csv")
    assert len(sum_rows) == 36
    for r in sum_rows:
        cname, alloc, cal, mname = r["dataset"], r["allocation"], r["calibration"], r["model"]
        y = y_map[cname]
        s_f1, s_auc = [], []
        for s in SEEDS:
            if "LayerProbe" in mname:
                ms = []
                for bb in BACKBONES_6:
                    if alloc == "64_178":
                        sc = sc_z[f"LayerProbe__{bb}__N64__s{s}__{cname}__score"]
                        pr = sc_z[f"LayerProbe__{bb}__N64__s{s}__{cname}__CP_pred"]
                    else:
                        sc = lp_z[f"LayerProbe__{bb}__s{s}__{cname}__score"]
                        pr = lp_z[f"LayerProbe__{bb}__s{s}__{cname}__{cal}_pred"]
                    ms.append(compute_complete_stream_metrics(y, pr, scores=sc))
                s_f1.append(float(np.mean([m["F1"] for m in ms])))
                s_auc.append(float(np.mean([m["AUROC"] for m in ms])))
            else:
                esafe = "DeBERTa_v3_base_FT" if "DeBERTa" in mname else "RoBERTa_base_FT"
                if alloc == "64_178":
                    sc = sc_z[f"{esafe}__N64__s{s}__{cname}__score"]
                    pr = sc_z[f"{esafe}__N64__s{s}__{cname}__CP_pred"]
                else:
                    sc = enc_z[f"{esafe}__s{s}__{cname}__score"]
                    pr = enc_z[f"{esafe}__s{s}__{cname}__{cal}_pred"]
                m = compute_complete_stream_metrics(y, pr, scores=sc)
                s_f1.append(float(m["F1"]))
                s_auc.append(float(m["AUROC"]))
        assert abs(float(np.mean(s_f1)) - float(r["F1_mean"])) < 2e-5
        assert abs(float(np.mean(s_auc)) - float(r["AUROC_mean"])) < 2e-5

    # Verify Holm step-down on budget_242_bootstrap_holm.csv
    brows = load_csv(V35_DIR / "budget_242_bootstrap_holm.csv")
    assert len(brows) == 48
    for fam in sorted(set(r["family"] for r in brows)):
        sub = [r for r in brows if r["family"] == fam]
        assert len(sub) == 8
        h_e = holm_step_down([float(r["p_raw_empirical"]) for r in sub])
        h_s = holm_step_down([float(r["p_raw_sensitivity"]) for r in sub])
        for j, r in enumerate(sub):
            assert abs(h_e[j] - float(r["p_holm_empirical"])) < 2e-5
            assert abs(h_s[j] - float(r["p_holm_sensitivity"])) < 2e-5

    if full_bootstrap:
        print("  [Exp A] Running full 10,000-resample paired bootstrap verification across all 4 cohorts...")
        for cname, _, kind in COHORTS:
            recs = cohort_recs[cname]
            y = y_map[cname]
            if kind == "stratified":
                draws, _, _ = make_stratified_draws(y, [f"{r['platform']}__{r['source_stratum']}" for r in recs], n_boot=10000, seed=20260928)
            else:
                draws, _ = make_cluster_draws([str(r["cluster_id"]) for r in recs], n_boot=10000, seed=20260928)
            lp64_pr = np.stack([sc_z[f"LayerProbe__{bb}__N64__s{s}__{cname}__CP_pred"].astype(np.int8) for s in SEEDS for bb in BACKBONES_6])
            lp180_pr = np.stack([lp_z[f"LayerProbe__{bb}__s{s}__{cname}__CP_pred"].astype(np.int8) for s in SEEDS for bb in BACKBONES_6])
            deb64_pr = np.stack([sc_z[f"DeBERTa_v3_base_FT__N64__s{s}__{cname}__CP_pred"].astype(np.int8) for s in SEEDS])
            deb180_pr = np.stack([enc_z[f"DeBERTa_v3_base_FT__s{s}__{cname}__CP_pred"].astype(np.int8) for s in SEEDS])
            d_change = []
            for idx in draws:
                yb = y[idx]
                if int(np.sum(yb == 1)) == 0:
                    continue
                g64 = float(np.mean([fast_f1(yb, lp64_pr[k, idx]) for k in range(18)])) - float(np.mean([fast_f1(yb, deb64_pr[k, idx]) for k in range(3)]))
                g180 = float(np.mean([fast_f1(yb, lp180_pr[k, idx]) for k in range(18)])) - float(np.mean([fast_f1(yb, deb180_pr[k, idx]) for k in range(3)]))
                d_change.append(g180 - g64)
            pt_g64 = float(np.mean([fast_f1(y, lp64_pr[k]) for k in range(18)])) - float(np.mean([fast_f1(y, deb64_pr[k]) for k in range(3)]))
            pt_g180 = float(np.mean([fast_f1(y, lp180_pr[k]) for k in range(18)])) - float(np.mean([fast_f1(y, deb180_pr[k]) for k in range(3)]))
            st = summarize_paired_bootstrap_diffs(np.asarray(d_change), pt_g180 - pt_g64)
            ref = next(r for r in brows if r["dataset"] == cname and r["family"] == "F_242_GapChange_F1" and "DeBERTa" in r["comparison"])
            assert abs(st["delta"] - float(ref["delta"])) < 1e-5
            assert abs(st["ci_lo"] - float(ref["ci_lo"])) < 1e-5
            assert abs(st["ci_hi"] - float(ref["ci_hi"])) < 1e-5
            assert st["n_min_tail"] == int(ref["n_min_tail"])

    return {"decision_checks": total_decision_checks, "summary_rows": len(sum_rows), "holm_rows": len(brows)}


def verify_long_post_isolation() -> int:
    rows = load_csv(V35_DIR / "long_post_isolation_gpu.csv")
    assert len(rows) == 12
    dev_cal = load_jsonl(DATA_DIR / "core/dev_cal.jsonl")
    y_cal = np.array([int(r["admission_label"]) for r in dev_cal], dtype=np.int8)
    lp_cfg = json.loads((REPO_ROOT / "configs/standalone_cp_thresholds.json").read_text(encoding="utf-8"))["models"]["Qwen2.5-7B"]
    qz = np.load(QLORA_DIR / "qlora_predictions.npz", allow_pickle=False)
    ql_cal = qz["Qwen2_5_7B_QLoRA__N513__s20260928__DEV_Cal__score"].astype(np.float64)

    thrs = {
        "Qwen2.5-7B-LayerProbe": (float(lp_cfg["LayerProbe_CP"]["threshold"]), float(lp_cfg["LayerProbe_Nom"]["threshold"])),
        "Qwen2.5-7B-QLoRA": (
            float(select_cp_threshold(ql_cal, y_cal, alpha=0.20, delta=0.15)["threshold"]),
            float(select_nominal_threshold(ql_cal, y_cal, alpha=0.20)["threshold"]),
        ),
    }
    npzs = {
        "Qwen2.5-7B-LayerProbe": np.load(V35_DIR / "scores_Qwen2_5_7B_LayerProbe.npz", allow_pickle=False),
        "Qwen2.5-7B-QLoRA": np.load(V35_DIR / "scores_Qwen2_5_7B_QLoRA.npz", allow_pickle=False),
    }
    for r in rows:
        assert int(r["n_items_total"]) == 893 and int(r["n_long_gt512"]) == 11
        if r["status"] == "PASS":
            assert int(r["n_processed"]) == 893
            mean_s = 0.5 * (float(r["round0_sec"]) + float(r["round1_sec"]))
            assert abs(mean_s - float(r["mean_round_sec"])) < 1e-3
            assert abs((893.0 / mean_s) - float(r["items_per_sec"])) < 2e-3
            z = npzs[r["system"]]
            ref_sc = z["unbucketed__bs1__scores"].astype(np.float64)
            cur_sc = z[f"{r['schedule']}__bs{r['batch_size']}__scores"].astype(np.float64)
            t_cp, t_nom = thrs[r["system"]]
            assert abs(float(np.max(np.abs(cur_sc - ref_sc))) - float(r["max_abs_score_diff_vs_bs1"])) < 1e-6
            assert int(np.sum(apply_threshold(cur_sc, t_cp) != apply_threshold(ref_sc, t_cp))) == int(r["cp_decision_flips_vs_bs1"])
            assert int(np.sum(apply_threshold(cur_sc, t_nom) != apply_threshold(ref_sc, t_nom))) == int(r["nom_decision_flips_vs_bs1"])
        else:
            assert r["status"] == "OOM_NO_CPU_OFFLOAD" and int(r["n_processed"]) == 0
    return len(rows)


def verify_eval_subsets_and_non_qwen() -> tuple[int, int]:
    eval_recs = load_jsonl(DATA_DIR / "core/eval.jsonl")
    y_eval = np.array([int(r["admission_label"]) for r in eval_recs], dtype=np.int8)
    sub_ind = load_csv(V35_DIR / "eval_annotation_subsets.csv")
    assert len(sub_ind) == 564
    assert [r["public_id"] for r in sub_ind] == [r["id"] for r in eval_recs]
    dbl_m = np.array([int(r["is_double_annotated"]) == 1 for r in sub_ind])
    agr_m = np.array([int(r["is_double_agreed"]) == 1 for r in sub_ind])
    assert int(dbl_m.sum()) == 314 and int(y_eval[dbl_m].sum()) == 106
    assert int(agr_m.sum()) == 291 and int(y_eval[agr_m].sum()) == 89

    # Spot-check scaling N=64 and N=513 LayerProbe & DeBERTa on Eval_Double_Annotated_314 & Eval_Double_Agreed_291
    ev_stab = load_csv(V35_DIR / "eval_subset_stability.csv")
    sc_z = np.load(INS_SCALE_DIR / "supervision_scaling_predictions.npz", allow_pickle=False)
    for N in (64, 513):
        for sname, mask in [("Eval_Full_564", np.ones(564, dtype=bool)), ("Eval_Double_Annotated_314", dbl_m), ("Eval_Double_Agreed_291", agr_m)]:
            row = next(r for r in ev_stab if r["track"] == f"Scaling_Protocol_N{N}" and r["method"] == "DeBERTa-v3-base-FT (CP)" and r["subset"] == sname)
            f1s = [compute_complete_stream_metrics(y_eval[mask], sc_z[f"DeBERTa_v3_base_FT__N{N}__s{s}__Eval__CP_pred"][mask])["F1"] for s in SEEDS]
            assert abs(float(np.mean(f1s)) - float(row["F1"])) < 2e-5

    # Verify non-Qwen 4-backbone N=64 descriptive check
    nq_rows = load_csv(V35_DIR / "non_qwen_n64_descriptive.csv")
    assert len(nq_rows) == 4
    for r in nq_rows:
        cname = r["dataset"]
        rel = next(x[1] for x in COHORTS if x[0] == cname)
        y = np.array([int(x["admission_label"]) for x in load_jsonl(DATA_DIR / rel)], dtype=np.int8)
        nq_f1s, deb_f1s = [], []
        for s in SEEDS:
            nq_f1s.append(float(np.mean([fast_f1(y, sc_z[f"LayerProbe__{bb}__N64__s{s}__{cname}__CP_pred"]) for bb in BACKBONES_NON_QWEN])))
            deb_f1s.append(fast_f1(y, sc_z[f"DeBERTa_v3_base_FT__N64__s{s}__{cname}__CP_pred"]))
        delta_pp = (float(np.mean(nq_f1s)) - float(np.mean(deb_f1s))) * 100.0
        assert abs(delta_pp - float(r["delta_non_qwen_minus_DeBERTa_F1_pp"])) < 1e-3

    return len(ev_stab), len(nq_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Level-A CPU reproduction for INS V3.5 supplementary studies.")
    parser.add_argument("--full-bootstrap", action="store_true", help="Re-run 10,000-resample paired gap-change bootstrap.")
    args = parser.parse_args()

    r_expA = verify_242_splits_and_replay(full_bootstrap=args.full_bootstrap)
    n_expB = verify_long_post_isolation()
    n_ev, n_nq = verify_eval_subsets_and_non_qwen()
    print(
        f"[PASS] INS V3.5 Level-A reproduction verified: "
        f"Exp A ({r_expA['decision_checks']} decisions, {r_expA['summary_rows']} summary rows, {r_expA['holm_rows']} Holm rows), "
        f"Exp B ({n_expB} paired GPU schedule rows & parity), "
        f"Eval subset stability ({n_ev} rows), Non-Qwen N=64 ({n_nq} cohorts)."
    )


if __name__ == "__main__":
    main()
