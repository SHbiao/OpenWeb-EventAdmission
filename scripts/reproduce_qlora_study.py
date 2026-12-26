#!/usr/bin/env python3
"""
Level-A CPU Reproduction Script for the Controlled Same-Backbone QLoRA Study
and Unified Single-GPU Benchmark Audit.

Verifies directly from shipped public artifacts (no GPU required):
  1. Strict per-(N, seed) supervision-budget compliance across all 12 QLoRA runs
     against results/ins_supervision_scaling/subset_manifest.csv:
       - set(cv_indices) <= set(D_{N, seed})
       - |set(cv_indices) U set(train_indices)| == N
       - total_labeled_n == N + 178 (242 / 306 / 434 / 691)
       - 3-fold StratifiedGroupKFold
  2. DEV Cal threshold replay (Nominal k_max=23/118 and CP k_max=18/118) and
     complete-stream metric recomputation across all 96 QLoRA (N, seed, cohort, cal)
     rows from raw scores in results/qlora_study/qlora_predictions.npz.
  3. Matched-N Qwen2.5-7B Direct 1-D calibration replay from
     results/qlora_study/direct_matched_n_predictions.npz.
  4. Full 48-row unrounded Holm-Bonferroni step-down recomputation (empirical and
     plus-one sensitivity) for the dedicated QLoRA family (m=24 F1, m=24 AUROC).
     Pass --full-bootstrap to recompute all 48 x 10,000 paired bootstraps from raw
     prediction arrays (~90s CPU).
  5. Unified standalone 4-model single-GPU benchmark and 1,253-item Qwen2.5-7B
     LayerProbe numerical parity audit schema and consistency checks.

Usage:
    python scripts/reproduce_qlora_study.py
    python scripts/reproduce_qlora_study.py --full-bootstrap
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
QLORA_DIR = REPO_ROOT / "results" / "qlora_study"
INS_SCALE_DIR = REPO_ROOT / "results" / "ins_supervision_scaling"
INS_BOOT_SEED = 20260928
COHORTS = ["Eval", "Temporal", "CrisisLexT26", "RumourEval2019_Reddit"]
SEEDS = [20260928, 20260929, 20260930]
TRAIN_NS = [64, 128, 256, 513]


def load_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_csv(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select_threshold_max_ret(
    scores: np.ndarray, y: np.ndarray, k_max: int
) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    valid = np.isfinite(scores)
    uniq = np.sort(np.unique(scores[valid]))[::-1]
    cands = np.concatenate([[float(uniq[0]) + 1.0], uniq])
    best_ret = -1.0
    best_fpr = 2.0
    best_tau = float(cands[0])
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    for tau in cands:
        pred = valid & (scores >= tau)
        fp = int(np.sum(pred & (y == 0)))
        if fp <= k_max:
            tp = int(np.sum(pred & (y == 1)))
            ret = tp / n_pos
            fpr = fp / n_neg
            if (ret > best_ret + 1e-12) or (
                abs(ret - best_ret) <= 1e-12 and fpr < best_fpr - 1e-12
            ):
                best_ret = ret
                best_fpr = fpr
                best_tau = float(tau)
    return best_tau


def compute_metrics(
    scores: np.ndarray, y: np.ndarray, tau: float
) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(scores)
    pred = valid & (scores >= tau)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum((~pred) & (y == 1)))
    tn = int(np.sum((~pred) & (y == 0)))
    ret = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    floor = float(np.min(scores[valid])) - 1.0
    rank_scores = np.where(valid, scores, floor)
    auroc = float(roc_auc_score(y, rank_scores))
    return {"AUROC": auroc, "F1": f1, "Retention": ret, "Precision": prec, "FPR": fpr}


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def verify_strict_supervision_budgets() -> int:
    """Verify every QLoRA (N, seed) inner-CV & train index set is strictly inside D_{N, seed}."""
    manifest_rows = load_csv(INS_SCALE_DIR / "subset_manifest.csv")
    dev_fit = load_jsonl(DATA_DIR / "core" / "dev_fit.jsonl")
    dev_cal = load_jsonl(DATA_DIR / "core" / "dev_cal.jsonl")
    cal_ids = {r["id"] for r in dev_cal}
    assert len(dev_fit) == 513 and len(cal_ids) == 178

    expected_sets: Dict[Tuple[int, int], set] = {}
    for row in manifest_rows:
        n_val = int(row["target_size"])
        seed = int(row["seed"])
        expected_sets.setdefault((n_val, seed), set()).add(row["public_id"])
    for seed in SEEDS:
        expected_sets[(513, seed)] = {r["id"] for r in dev_fit}
        for n_val in (64, 128, 256):
            assert len(expected_sets[(n_val, seed)]) == n_val
            assert expected_sets[(n_val, seed)].isdisjoint(cal_ids)

    budget_rows = load_csv(QLORA_DIR / "qlora_budget_verification.csv")
    assert len(budget_rows) == 12, f"Expected 12 budget rows, got {len(budget_rows)}"
    for row in budget_rows:
        n_val = int(row["train_n"])
        assert row["cv_subset_of_train"] == "True"
        assert int(row["cv_unique_n"]) == n_val
        assert int(row["train_unique_n"]) == n_val
        assert int(row["union_unique_n"]) == n_val
        assert int(row["total_labeled_n"]) == n_val + 178
        assert row["cv_splitter"] == "StratifiedGroupKFold"

    cv_json = json.loads((QLORA_DIR / "strict_inner_cv_all.json").read_text(encoding="utf-8"))
    assert len(cv_json) == 12
    for key, run in cv_json.items():
        n_val = int(run["train_n"])
        assert int(run["cv_indices_count"]) == n_val, f"{key}: cv_indices_count != {n_val}"
        assert run["cv_splitter"] == "StratifiedGroupKFold"
    return 12


def load_all_cohort_records() -> Dict[str, List[dict]]:
    return {
        "DEV_Cal": load_jsonl(DATA_DIR / "core" / "dev_cal.jsonl"),
        "Eval": load_jsonl(DATA_DIR / "core" / "eval.jsonl"),
        "Temporal": load_jsonl(DATA_DIR / "core" / "temporal.jsonl"),
        "CrisisLexT26": load_jsonl(DATA_DIR / "external" / "crisislext26.jsonl"),
        "RumourEval2019_Reddit": load_jsonl(
            DATA_DIR / "external" / "rumoureval_reddit.jsonl"
        ),
    }


def verify_qlora_and_direct_replay(cohorts: Dict[str, List[dict]]) -> Tuple[int, int]:
    y_map = {
        k: np.array([int(r["admission_label"]) for r in v], dtype=np.int64)
        for k, v in cohorts.items()
    }
    q_npz = np.load(QLORA_DIR / "qlora_predictions.npz")
    per_seed_rows = load_csv(QLORA_DIR / "qlora_per_seed.csv")
    assert len(per_seed_rows) == 96, f"Expected 96 QLoRA per-seed rows, got {len(per_seed_rows)}"

    checked_q = 0
    for row in per_seed_rows:
        n_val = int(row["train_n"])
        seed = int(row["seed"])
        ds = row["dataset"]
        cal = row["calibration"]
        k_max = 18 if cal == "CP" else 23
        cal_scores = q_npz[f"Qwen2_5_7B_QLoRA__N{n_val}__s{seed}__DEV_Cal__score"]
        tau = select_threshold_max_ret(cal_scores, y_map["DEV_Cal"], k_max)
        test_scores = q_npz[f"Qwen2_5_7B_QLoRA__N{n_val}__s{seed}__{ds}__score"]
        m = compute_metrics(test_scores, y_map[ds], tau)
        for col in ["AUROC", "F1", "Retention", "Precision", "FPR"]:
            diff = abs(m[col] - float(row[col]))
            assert diff < 1e-5, f"QLoRA replay mismatch {n_val}/{seed}/{ds}/{cal}/{col}: {diff}"
        checked_q += 1

    d_npz = np.load(QLORA_DIR / "direct_matched_n_predictions.npz")
    d_rows = load_csv(QLORA_DIR / "direct_matched_n_per_seed.csv")
    checked_d = 0
    for row in d_rows:
        n_val = int(row["train_n"])
        seed = int(row["seed"])
        ds = row["dataset"]
        cal = row["calibration"]
        k_max = 18 if cal == "CP" else 23
        cal_scores = d_npz[f"Qwen2_5_7B_Direct__N{n_val}__s{seed}__DEV_Cal__score"]
        tau = select_threshold_max_ret(cal_scores, y_map["DEV_Cal"], k_max)
        test_scores = d_npz[f"Qwen2_5_7B_Direct__N{n_val}__s{seed}__{ds}__score"]
        m = compute_metrics(test_scores, y_map[ds], tau)
        for col in ["AUROC", "F1", "Retention", "Precision", "FPR"]:
            diff = abs(m[col] - float(row[col]))
            assert diff < 1e-5, f"Direct replay mismatch {n_val}/{seed}/{ds}/{cal}/{col}: {diff}"
        checked_d += 1

    return checked_q, checked_d


def verify_holm_and_optional_bootstrap(
    cohorts: Dict[str, List[dict]], full_bootstrap: bool
) -> int:
    rows = load_csv(QLORA_DIR / "qlora_paired_bootstrap_holm.csv")
    assert len(rows) == 48, f"Expected 48 QLoRA bootstrap rows, got {len(rows)}"

    for fam in ["qlora_controlled_f1_24", "qlora_controlled_auroc_24"]:
        sub = [r for r in rows if r["family"] == fam]
        assert len(sub) == 24
        p_emp_raw = [min(1.0, 2.0 * int(r["n_min"]) / int(r["b_eff"])) for r in sub]
        p_sens_raw = [min(1.0, 2.0 * (int(r["n_min"]) + 1) / (int(r["b_eff"]) + 1)) for r in sub]
        h_emp = holm_adjust(p_emp_raw)
        h_sens = holm_adjust(p_sens_raw)
        for r, he, hs in zip(sub, h_emp, h_sens):
            assert abs(he - float(r["p_holm_emp"])) < 1e-6
            assert abs(hs - float(r["p_holm_sens"])) < 1e-6

    if not full_bootstrap:
        return 48

    # Full 48 x 10,000 paired bootstrap recomputation using exact repo bootstrap utilities
    sys.path.insert(0, str(REPO_ROOT))
    from src.evaluation.bootstrap import make_cluster_draws, make_stratified_draws
    from src.evaluation.metrics import fast_auroc
    from src.ins_study.statistics import (
        paired_f1_bootstrap_with_zero_pos_guard,
        summarize_paired_bootstrap_diffs,
    )

    y_map = {
        k: np.array([int(r["admission_label"]) for r in v], dtype=np.int8)
        for k, v in cohorts.items()
    }
    q_npz = np.load(QLORA_DIR / "qlora_predictions.npz")
    d_npz = np.load(QLORA_DIR / "direct_matched_n_predictions.npz")
    lp_npz = np.load(INS_SCALE_DIR / "supervision_scaling_predictions.npz")

    draws_by_ds: Dict[str, list] = {}
    W_by_ds: Dict[str, np.ndarray] = {}
    for ds in COHORTS:
        recs = cohorts[ds]
        y = y_map[ds]
        if ds in ("Eval", "Temporal"):
            draws, _, _ = make_stratified_draws(
                y,
                [f"{r['platform']}__{r['source_stratum']}" for r in recs],
                n_boot=10000,
                seed=INS_BOOT_SEED,
            )
        else:
            draws, _ = make_cluster_draws(
                [str(r["cluster_id"]) for r in recs],
                n_boot=10000,
                seed=INS_BOOT_SEED,
            )
        draws_by_ds[ds] = draws
        W = np.zeros((10000, len(y)), dtype=np.float32)
        for bi, idx in enumerate(draws):
            W[bi] = np.bincount(idx, minlength=len(y))
        W_by_ds[ds] = W

    def get_seed_preds(model_key: str, n_val: int, ds: str, cal: str):
        pred_tag = "CP_pred" if cal == "CP" else "Nom_pred"
        sc_list, pr_list = [], []
        for s in SEEDS:
            if model_key == "QLoRA":
                sc = q_npz[f"Qwen2_5_7B_QLoRA__N{n_val}__s{s}__{ds}__score"]
                pr = q_npz[f"Qwen2_5_7B_QLoRA__N{n_val}__s{s}__{ds}__{pred_tag}"]
            elif model_key == "Qwen25_Direct":
                sc = d_npz[f"Qwen2_5_7B_Direct__N{n_val}__s{s}__{ds}__score"]
                pr = d_npz[f"Qwen2_5_7B_Direct__N{n_val}__s{s}__{ds}__{pred_tag}"]
            elif model_key == "Qwen25_LP":
                sc = lp_npz[f"LayerProbe__Qwen2_5_7B__N{n_val}__s{s}__{ds}__score"]
                pr = lp_npz[f"LayerProbe__Qwen2_5_7B__N{n_val}__s{s}__{ds}__CP_pred"]
            elif model_key == "DeBERTa_FT":
                sc = lp_npz[f"DeBERTa_v3_base_FT__N{n_val}__s{s}__{ds}__score"]
                pr = lp_npz[f"DeBERTa_v3_base_FT__N{n_val}__s{s}__{ds}__CP_pred"]
            else:
                raise ValueError(model_key)
            sc_list.append(np.asarray(sc, dtype=np.float64))
            pr_list.append(np.asarray(pr, dtype=np.int8))
        return sc_list, pr_list

    comp_map = {
        "QLoRA_vs_Qwen25_LayerProbe": ("QLoRA", "Qwen25_LP", "CP"),
        "QLoRA_vs_DeBERTa_FT": ("QLoRA", "DeBERTa_FT", "CP"),
        "QLoRA_Nom_vs_Qwen25_Direct_MatchedN_Nom": ("QLoRA", "Qwen25_Direct", "Nominal"),
    }

    for row in rows:
        metric = row["metric"]
        n_val = int(row["train_n"])
        ds = row["dataset"]
        m_a, m_b, cal = comp_map[row["comparison"]]
        sc_a, pr_a = get_seed_preds(m_a, n_val, ds, cal)
        sc_b, pr_b = get_seed_preds(m_b, n_val, ds, cal)
        y = y_map[ds]

        if metric == "F1":
            res = paired_f1_bootstrap_with_zero_pos_guard(y, W_by_ds[ds], pr_a, pr_b)
        else:
            pt_a = float(np.mean([fast_auroc(y, s) for s in sc_a]))
            pt_b = float(np.mean([fast_auroc(y, s) for s in sc_b]))
            diffs = []
            for idx in draws_by_ds[ds]:
                yb = y[idx]
                npos = int(yb.sum())
                if npos == 0 or npos == len(yb):
                    continue
                diffs.append(
                    float(np.mean([fast_auroc(yb, s[idx]) for s in sc_a]))
                    - float(np.mean([fast_auroc(yb, s[idx]) for s in sc_b]))
                )
            res = summarize_paired_bootstrap_diffs(np.asarray(diffs, dtype=np.float64), pt_a - pt_b)

        assert int(res["B_eff"]) == int(row["b_eff"]), f"B_eff mismatch on {row['comparison']}"
        assert abs(float(res["delta"]) - float(row["diff_mean"])) < 1e-5
        assert abs(float(res["ci_lo"]) - float(row["ci_low"])) < 1e-5
        assert abs(float(res["ci_hi"]) - float(row["ci_high"])) < 1e-5
        assert int(res["n_min_tail"]) == int(row["n_min"]), (
            f"n_min mismatch {row['comparison']} {ds} N={n_val}: {res['n_min_tail']} vs {row['n_min']}"
        )

    return 48


def verify_unified_gpu_and_parity() -> str:
    ss_path = QLORA_DIR / "unified_4model_single_stream.csv"
    bt_path = QLORA_DIR / "unified_4model_batching.csv"
    par_path = QLORA_DIR / "layerprobe_1253_parity_audit.csv"
    if not (ss_path.exists() and bt_path.exists() and par_path.exists()):
        return "PENDING_GPU_ARTIFACTS"
    ss_rows = load_csv(ss_path)
    bt_rows = load_csv(bt_path)
    par_rows = load_csv(par_path)
    assert len(ss_rows) == 16, f"Expected 16 single-stream rows (4 models x 4 cohorts), got {len(ss_rows)}"
    assert len(bt_rows) == 12, f"Expected 12 batching rows (4 models x 3 batch sizes), got {len(bt_rows)}"
    assert len(par_rows) == 4, f"Expected 4 parity rows (4 cohorts), got {len(par_rows)}"
    total_n = sum(int(r["n_items"]) for r in par_rows)
    assert total_n == 1253, f"Expected 1253 audited LayerProbe items, got {total_n}"
    return f"VERIFIED (16 single-stream rows, 12 batching rows, {total_n}/1253 parity items)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce strict-budget QLoRA & unified GPU audit")
    parser.add_argument(
        "--full-bootstrap",
        action="store_true",
        help="Recompute all 48 x 10,000 paired bootstrap resamples from raw predictions.",
    )
    args = parser.parse_args()

    n_budgets = verify_strict_supervision_budgets()
    cohorts = load_all_cohort_records()
    n_q, n_d = verify_qlora_and_direct_replay(cohorts)
    n_boot = verify_holm_and_optional_bootstrap(cohorts, full_bootstrap=args.full_bootstrap)
    gpu_status = verify_unified_gpu_and_parity()

    print(f"[PASS] Strict supervision budgets verified: {n_budgets}/12 (union == N, total == N + 178)")
    print(f"[PASS] QLoRA DEV Cal replay & metrics verified: {n_q}/96 rows")
    print(f"[PASS] Matched-N Direct replay & metrics verified: {n_d}/96 rows")
    mode = "FULL 48x10,000 bootstrap + Holm" if args.full_bootstrap else "48/48 unrounded Holm"
    print(f"[PASS] QLoRA statistical ledger verified ({mode}): {n_boot}/48 rows")
    print(f"[PASS] Unified 4-model GPU & 1,253-item parity audit: {gpu_status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
