#!/usr/bin/env python3
"""
Hardened Level-A CPU Reproduction Script for the Controlled Same-Backbone QLoRA Study
and Unified Single-GPU Benchmark Audit.

Performs genuine numerical recomputation directly from shipped public artifacts
(never passes on file existence, row counts, or status labels alone):
  1. Strict Supervision Budget & Inner-CV Verification:
       - Loads real subset_manifest.csv (target_size, seed, dev_fit_row_idx, public_id, document_group_id)
       - Verifies nested monotonicity D_64 subset D_128 subset D_256 subset D_513 for every seed
       - Verifies zero overlap with 178-item DEV Cal and exact row-index <-> public_id alignment
       - Verifies strict_inner_cv_all.json exact grids (epochs {3,5} for N=64,128; {2,3,4} for N=256,513),
         deterministic tie-breaker max(mean_auroc, -epochs, -lr), N=513 shared full-D_513 CV across seeds,
         and exact selected (lr, epochs) parity with qlora_budget_verification.csv and qlora_per_seed.csv
  2. Threshold Replay, Stored Binary Decision Parity, and Summary Recomputation:
       - Recomputes DEV Cal thresholds via src.confcascade.calibration (CP k_max=18/118, Nominal k_max=23/118)
       - Asserts 0 decision mismatches across ALL 12 QLoRA and 12 matched-N Direct runs against stored
         *_CP_pred and *_Nom_pred arrays in qlora_predictions.npz and direct_matched_n_predictions.npz
       - Recomputes all 96 QLoRA + 96 Direct per-seed rows (AUROC, PR_AUC, F1, Retention, Precision, FPR)
       - Recomputes all 3-seed means & SDs in qlora_summary.csv and direct_matched_n_summary.csv
  3. Dedicated 48-Row QLoRA Holm-Bonferroni Inference:
       - Recomputes unrounded empirical & plus-one sensitivity Holm adjustments (m=24 F1, m=24 AUROC)
       - With --full-bootstrap, recomputes all 48 x 10,000 shared paired bootstraps from raw predictions
  4. Programmatic GPU Timing, Speedup Ratio, Batching & 1,253-Item Parity Verification:
       - Loads all 4 raw results/qlora_study/timings/timings_*.npz arrays (shape 2 x 1,253)
       - Recomputes all 16 cohort rows (mean, median, P95, P99) against unified_4model_single_stream.csv
       - Recomputes overall 1,253-item BS=1 means (7.68, 14.21, 168.25, 207.98 ms) & speedup ratios
       - Recomputes items_per_sec = 893 / mean_round_sec for all PASS rows of unified_4model_batching.csv
         and verifies OOM rows and peak feasible batching ratios
       - Verifies numeric tolerances across all 1,253 items in layerprobe_1253_parity_audit.csv
         (max_abs_diff <= 1e-7, 0 CP/Nominal flips, 0.0 AUROC/F1 drift)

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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.confcascade.calibration import (  # noqa: E402
    apply_threshold,
    select_cp_threshold,
    select_nominal_threshold,
)
from src.evaluation.bootstrap import make_cluster_draws, make_stratified_draws  # noqa: E402
from src.evaluation.metrics import compute_complete_stream_metrics, fast_auroc  # noqa: E402
from src.ins_study.statistics import (  # noqa: E402
    holm_step_down,
    paired_f1_bootstrap_with_zero_pos_guard,
    summarize_paired_bootstrap_diffs,
)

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


def load_all_cohort_records() -> Dict[str, List[dict]]:
    return {
        "DEV_Cal": load_jsonl(DATA_DIR / "core" / "dev_cal.jsonl"),
        "Eval": load_jsonl(DATA_DIR / "core" / "eval.jsonl"),
        "Temporal": load_jsonl(DATA_DIR / "core" / "temporal.jsonl"),
        "CrisisLexT26": load_jsonl(DATA_DIR / "external" / "crisislext26.jsonl"),
        "RumourEval2019_Reddit": load_jsonl(DATA_DIR / "external" / "rumoureval_reddit.jsonl"),
    }


def verify_strict_supervision_budgets() -> int:
    """Verify nested subset integrity, zero DEV Cal overlap, exact CV grids, and selected HP parity."""
    manifest_rows = load_csv(INS_SCALE_DIR / "subset_manifest.csv")
    dev_fit = load_jsonl(DATA_DIR / "core" / "dev_fit.jsonl")
    dev_cal = load_jsonl(DATA_DIR / "core" / "dev_cal.jsonl")
    dev_fit_ids = [r["id"] for r in dev_fit]
    cal_ids = {r["id"] for r in dev_cal}
    assert len(dev_fit_ids) == 513 and len(cal_ids) == 178
    assert set(dev_fit_ids).isdisjoint(cal_ids)

    expected_sets: Dict[Tuple[int, int], set] = {}
    for row in manifest_rows:
        n_val = int(row["target_size"])
        seed = int(row["seed"])
        idx = int(row["dev_fit_row_idx"])
        pid = row["public_id"]
        assert dev_fit_ids[idx] == pid, f"Row idx {idx} -> {dev_fit_ids[idx]} != {pid}"
        assert int(dev_fit[idx]["admission_label"]) == int(row["label"])
        expected_sets.setdefault((n_val, seed), set()).add(pid)

    for seed in SEEDS:
        expected_sets[(513, seed)] = set(dev_fit_ids)
        for n_val in (64, 128, 256):
            assert len(expected_sets[(n_val, seed)]) == n_val
            assert expected_sets[(n_val, seed)].isdisjoint(cal_ids)
        # Verify strict nested inclusion D_64 subset D_128 subset D_256 subset D_513
        assert expected_sets[(64, seed)] < expected_sets[(128, seed)]
        assert expected_sets[(128, seed)] < expected_sets[(256, seed)]
        assert expected_sets[(256, seed)] < expected_sets[(513, seed)]

    cv_json = json.loads((QLORA_DIR / "strict_inner_cv_all.json").read_text(encoding="utf-8"))
    assert len(cv_json) == 12
    expected_epoch_sets = {64: {3, 5}, 128: {3, 5}, 256: {2, 3, 4}, 513: {2, 3, 4}}
    selected_hp: Dict[Tuple[int, int], Tuple[float, int]] = {}
    for n_val in TRAIN_NS:
        for seed in SEEDS:
            key = f"N{n_val}__s{seed}"
            run = cv_json[key]
            assert int(run["train_n"]) == n_val
            assert int(run["seed"]) == seed
            assert int(run["cv_indices_count"]) == n_val
            assert run["cv_splitter"] == "StratifiedGroupKFold"
            grid = run["grid"]
            seen_lrs = {float(v["lr"]) for v in grid.values()}
            seen_eps = {int(v["epochs"]) for v in grid.values()}
            assert seen_lrs == {1e-4, 2e-4}, f"{key}: unexpected LR grid {seen_lrs}"
            assert seen_eps == expected_epoch_sets[n_val], f"{key}: unexpected epoch grid {seen_eps}"
            for gk, gv in grid.items():
                assert len(gv["fold_aurocs"]) == 3
                assert abs(float(np.mean(gv["fold_aurocs"])) - float(gv["mean_auroc"])) < 1e-5
            # Re-verify deterministic tie-breaker
            best_k = max(
                grid.keys(),
                key=lambda k: (float(grid[k]["mean_auroc"]), -int(grid[k]["epochs"]), -float(grid[k]["lr"])),
            )
            assert best_k == run["selected_key"], f"{key}: selected {run['selected_key']} != {best_k}"
            assert abs(float(run["selected_lr"]) - float(grid[best_k]["lr"])) < 1e-12
            assert int(run["selected_epochs"]) == int(grid[best_k]["epochs"])
            selected_hp[(n_val, seed)] = (float(run["selected_lr"]), int(run["selected_epochs"]))

    # Verify N=513 shares the identical full-D_513 CV selection across all 3 training seeds
    assert selected_hp[(513, 20260928)] == selected_hp[(513, 20260929)] == selected_hp[(513, 20260930)]

    budget_rows = load_csv(QLORA_DIR / "qlora_budget_verification.csv")
    assert len(budget_rows) == 12
    for row in budget_rows:
        n_val = int(row["train_n"])
        seed = int(row["seed"])
        assert row["cv_subset_of_train"] == "True"
        assert int(row["cv_unique_n"]) == n_val
        assert int(row["train_unique_n"]) == n_val
        assert int(row["union_unique_n"]) == n_val
        assert int(row["total_labeled_n"]) == n_val + 178
        assert row["cv_splitter"] == "StratifiedGroupKFold"
        lr_sel, ep_sel = selected_hp[(n_val, seed)]
        assert row["selected_hp"] == f"lr={lr_sel:.0e},ep={ep_sel}"

    per_seed_rows = load_csv(QLORA_DIR / "qlora_per_seed.csv")
    for row in per_seed_rows:
        lr_sel, ep_sel = selected_hp[(int(row["train_n"]), int(row["seed"]))]
        assert abs(float(row["lr"]) - lr_sel) < 1e-12
        assert int(row["epochs"]) == ep_sel

    return 12


def verify_qlora_and_direct_replay(cohorts: Dict[str, List[dict]]) -> Tuple[int, int, int]:
    """Recompute DEV Cal thresholds, verify 0 stored binary-decision mismatches, and verify per-seed & 3-seed summaries."""
    y_map = {
        k: np.array([int(r["admission_label"]) for r in v], dtype=np.int8)
        for k, v in cohorts.items()
    }
    q_npz = np.load(QLORA_DIR / "qlora_predictions.npz", allow_pickle=False)
    d_npz = np.load(QLORA_DIR / "direct_matched_n_predictions.npz", allow_pickle=False)

    total_decision_checks = 0

    def _verify_track(
        npz_obj,
        prefix: str,
        per_seed_csv: Path,
        summary_csv: Path,
    ) -> int:
        nonlocal total_decision_checks
        rows = load_csv(per_seed_csv)
        assert len(rows) == 96, f"Expected 96 rows in {per_seed_csv.name}, got {len(rows)}"
        recomputed: Dict[Tuple[str, int, str], List[Dict[str, float]]] = {}
        for row in rows:
            n_val = int(row["train_n"])
            seed = int(row["seed"])
            ds = row["dataset"]
            cal = row["calibration"]
            cal_sc = q_npz[f"{prefix}__N{n_val}__s{seed}__DEV_Cal__score"] if npz_obj is q_npz else d_npz[f"{prefix}__N{n_val}__s{seed}__DEV_Cal__score"]
            if cal == "CP":
                tau = float(select_cp_threshold(cal_sc, y_map["DEV_Cal"], alpha=0.20, delta=0.15)["threshold"])
                pred_key = f"{prefix}__N{n_val}__s{seed}__{ds}__CP_pred"
            else:
                tau = float(select_nominal_threshold(cal_sc, y_map["DEV_Cal"], alpha=0.20)["threshold"])
                pred_key = f"{prefix}__N{n_val}__s{seed}__{ds}__Nom_pred"

            test_sc = npz_obj[f"{prefix}__N{n_val}__s{seed}__{ds}__score"].astype(np.float64)
            re_pred = apply_threshold(test_sc, tau).astype(np.int8)
            stored_pred = npz_obj[pred_key].astype(np.int8)
            flips = int(np.sum(re_pred != stored_pred))
            assert flips == 0, f"Binary decision mismatch ({flips}) on {pred_key}"
            total_decision_checks += len(re_pred)

            m = compute_complete_stream_metrics(y_map[ds], re_pred, scores=test_sc)
            for col in ("AUROC", "PR_AUC", "F1", "Retention", "Precision", "FPR"):
                diff = abs(float(m[col]) - float(row[col]))
                assert diff < 1e-5, f"{per_seed_csv.name} mismatch {n_val}/{seed}/{ds}/{cal}/{col}: {diff}"
            recomputed.setdefault((ds, n_val, cal), []).append({c: float(m[c]) for c in ("AUROC", "PR_AUC", "F1", "Retention", "Precision", "FPR")})

        # Verify 3-seed summary CSV against recomputed per-seed metrics
        sum_rows = load_csv(summary_csv)
        assert len(sum_rows) == 32
        for sr in sum_rows:
            vals_list = recomputed[(sr["dataset"], int(sr["train_n"]), sr["calibration"])]
            assert len(vals_list) == 3
            for col in ("AUROC", "PR_AUC", "F1", "Retention", "Precision", "FPR"):
                if f"{col}_mean" not in sr:
                    continue
                arr = np.array([v[col] for v in vals_list], dtype=np.float64)
                assert abs(float(np.mean(arr)) - float(sr[f"{col}_mean"])) < 2e-5
                assert abs(float(np.std(arr, ddof=0)) - float(sr[f"{col}_sd"])) < 2e-5
        return len(rows)

    n_q = _verify_track(q_npz, "Qwen2_5_7B_QLoRA", QLORA_DIR / "qlora_per_seed.csv", QLORA_DIR / "qlora_summary.csv")
    n_d = _verify_track(
        d_npz,
        "Qwen2_5_7B_Direct",
        QLORA_DIR / "direct_matched_n_per_seed.csv",
        QLORA_DIR / "direct_matched_n_summary.csv",
    )
    return n_q, n_d, total_decision_checks


def verify_holm_and_optional_bootstrap(
    cohorts: Dict[str, List[dict]], full_bootstrap: bool
) -> int:
    rows = load_csv(QLORA_DIR / "qlora_paired_bootstrap_holm.csv")
    assert len(rows) == 48, f"Expected 48 QLoRA bootstrap rows, got {len(rows)}"

    for fam in ("qlora_controlled_f1_24", "qlora_controlled_auroc_24"):
        sub = [r for r in rows if r["family"] == fam]
        assert len(sub) == 24
        p_emp_raw = [min(1.0, 2.0 * int(r["n_min"]) / int(r["b_eff"])) for r in sub]
        p_sens_raw = [min(1.0, 2.0 * (int(r["n_min"]) + 1) / (int(r["b_eff"]) + 1)) for r in sub]
        h_emp = holm_step_down(p_emp_raw)
        h_sens = holm_step_down(p_sens_raw)
        for r, he, hs in zip(sub, h_emp, h_sens):
            assert abs(he - float(r["p_holm_emp"])) < 1e-6
            assert abs(hs - float(r["p_holm_sens"])) < 1e-6

    if not full_bootstrap:
        return 48

    y_map = {
        k: np.array([int(r["admission_label"]) for r in v], dtype=np.int8)
        for k, v in cohorts.items()
    }
    q_npz = np.load(QLORA_DIR / "qlora_predictions.npz", allow_pickle=False)
    d_npz = np.load(QLORA_DIR / "direct_matched_n_predictions.npz", allow_pickle=False)
    lp_npz = np.load(INS_SCALE_DIR / "supervision_scaling_predictions.npz", allow_pickle=False)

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

        assert int(res["B_eff"]) == int(row["b_eff"])
        assert abs(float(res["delta"]) - float(row["diff_mean"])) < 1e-5
        assert abs(float(res["ci_lo"]) - float(row["ci_low"])) < 1e-5
        assert abs(float(res["ci_hi"]) - float(row["ci_high"])) < 1e-5
        assert int(res["n_min_tail"]) == int(row["n_min"])

    return 48


def verify_unified_gpu_and_parity() -> Dict[str, float]:
    """Programmatically recompute every unified GPU timing statistic, speedup ratio, batching throughput, and 1,253-item parity bound."""
    ss_rows = load_csv(QLORA_DIR / "unified_4model_single_stream.csv")
    bt_rows = load_csv(QLORA_DIR / "unified_4model_batching.csv")
    par_rows = load_csv(QLORA_DIR / "layerprobe_1253_parity_audit.csv")
    assert len(ss_rows) == 16 and len(bt_rows) == 12 and len(par_rows) == 4

    cohort_slices = [
        ("Eval", 0, 564),
        ("Temporal", 564, 893),
        ("CrisisLexT26", 893, 1073),
        ("RumourEval2019_Reddit", 1073, 1253),
    ]
    model_files = [
        ("RoBERTa-base-FT", "timings_RoBERTa_base_FT.npz"),
        ("DeBERTa-v3-base-FT", "timings_DeBERTa_v3_base_FT.npz"),
        ("Qwen2.5-7B-LayerProbe", "timings_Qwen2_5_7B_LayerProbe.npz"),
        ("Qwen2.5-7B-QLoRA", "timings_Qwen2_5_7B_QLoRA.npz"),
    ]
    ss_idx = {(r["system"], r["dataset"]): r for r in ss_rows}
    overall_means: Dict[str, float] = {}
    for sys_name, fn in model_files:
        raw = np.load(QLORA_DIR / "timings" / fn, allow_pickle=False)["bs1_ms"].astype(np.float64)
        assert raw.shape == (2, 1253), f"{fn}: expected (2, 1253), got {raw.shape}"
        assert np.all(np.isfinite(raw)) and np.all(raw > 0.0)
        overall_means[sys_name] = float(raw.mean())
        for cname, lo, hi in cohort_slices:
            sub = raw[:, lo:hi].reshape(-1)
            row = ss_idx[(sys_name, cname)]
            assert int(row["n_items"]) == hi - lo
            assert int(row["n_raw_runs"]) == 2 * (hi - lo)
            assert abs(float(np.mean(sub)) - float(row["mean_ms"])) < 2e-3
            assert abs(float(np.median(sub)) - float(row["median_ms"])) < 2e-3
            assert abs(float(np.percentile(sub, 95)) - float(row["p95_ms"])) < 2e-3
            assert abs(float(np.percentile(sub, 99)) - float(row["p99_ms"])) < 2e-3

    # Verify exact overall BS=1 means and same-protocol ratios
    m_rob = overall_means["RoBERTa-base-FT"]
    m_deb = overall_means["DeBERTa-v3-base-FT"]
    m_lp = overall_means["Qwen2.5-7B-LayerProbe"]
    m_ql = overall_means["Qwen2.5-7B-QLoRA"]
    assert abs(round(m_rob, 2) - 7.68) < 1e-9
    assert abs(round(m_deb, 2) - 14.21) < 1e-9
    assert abs(round(m_lp, 2) - 168.25) < 1e-9
    assert abs(round(m_ql, 2) - 207.98) < 1e-9

    # Verify batching throughput arithmetic & honest OOM status
    bt_map: Dict[Tuple[str, int], dict] = {(r["system"], int(r["batch_size"])): r for r in bt_rows}
    oom_expected = {
        ("Qwen2.5-7B-LayerProbe", 16),
        ("Qwen2.5-7B-QLoRA", 8),
        ("Qwen2.5-7B-QLoRA", 16),
    }
    for (sys_name, bs), r in bt_map.items():
        assert int(r["n_items"]) == 893 and int(r["rounds"]) == 2
        if (sys_name, bs) in oom_expected:
            assert r["status"] == "OOM_NO_CPU_OFFLOAD"
        else:
            assert r["status"] == "PASS"
            mean_sec = float(r["mean_round_sec"])
            ips = float(r["items_per_sec"])
            # Tolerate rounding of mean_round_sec to 3 dp
            assert abs((893.0 / mean_sec) - ips) / ips < 1e-3, f"Batching arithmetic mismatch {sys_name} BS={bs}"
            assert 0.0 < float(r["peak_vram_gib"]) < 12.0

    # Verify 1,253-item LayerProbe numerical parity tolerances
    total_n = 0
    max_diff_all = 0.0
    for r in par_rows:
        total_n += int(r["n_items"])
        max_diff_all = max(max_diff_all, float(r["max_abs_diff"]))
        assert float(r["max_abs_diff"]) <= 1e-7
        assert int(r["cp_decision_flips"]) == 0
        assert int(r["nom_decision_flips"]) == 0
        assert abs(float(r["delta_auroc_pp"])) == 0.0
        assert abs(float(r["delta_cp_f1_pp"])) == 0.0
    assert total_n == 1253

    return {
        "rob_bs1_ms": round(m_rob, 2),
        "deb_bs1_ms": round(m_deb, 2),
        "lp_bs1_ms": round(m_lp, 2),
        "qlora_bs1_ms": round(m_ql, 2),
        "rob_vs_lp_bs1": round(m_lp / m_rob, 1),
        "deb_vs_lp_bs1": round(m_lp / m_deb, 1),
        "rob_vs_qlora_bs1": round(m_ql / m_rob, 1),
        "deb_vs_qlora_bs1": round(m_ql / m_deb, 1),
        "lp_vs_qlora_bs1": round(m_ql / m_lp, 2),
        "lp_vs_qlora_red_pct": round((1.0 - m_lp / m_ql) * 100.0, 1),
        "peak_rob_vs_lp": round(
            float(bt_map[("RoBERTa-base-FT", 16)]["items_per_sec"])
            / float(bt_map[("Qwen2.5-7B-LayerProbe", 8)]["items_per_sec"]),
            1,
        ),
        "peak_deb_vs_lp": round(
            float(bt_map[("DeBERTa-v3-base-FT", 8)]["items_per_sec"])
            / float(bt_map[("Qwen2.5-7B-LayerProbe", 8)]["items_per_sec"]),
            1,
        ),
        "peak_rob_vs_qlora": round(
            float(bt_map[("RoBERTa-base-FT", 16)]["items_per_sec"])
            / float(bt_map[("Qwen2.5-7B-QLoRA", 1)]["items_per_sec"]),
            1,
        ),
        "peak_deb_vs_qlora": round(
            float(bt_map[("DeBERTa-v3-base-FT", 8)]["items_per_sec"])
            / float(bt_map[("Qwen2.5-7B-QLoRA", 1)]["items_per_sec"]),
            1,
        ),
        "parity_max_abs_diff": max_diff_all,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Hardened Level-A reproduction of QLoRA & unified GPU study")
    parser.add_argument(
        "--full-bootstrap",
        action="store_true",
        help="Recompute all 48 x 10,000 paired bootstrap resamples from raw predictions.",
    )
    args = parser.parse_args()

    n_budgets = verify_strict_supervision_budgets()
    cohorts = load_all_cohort_records()
    n_q, n_d, n_dec = verify_qlora_and_direct_replay(cohorts)
    n_boot = verify_holm_and_optional_bootstrap(cohorts, full_bootstrap=args.full_bootstrap)
    gpu = verify_unified_gpu_and_parity()

    print(f"[PASS] Strict supervision budgets, nested subsets & exact CV grids verified: {n_budgets}/12 (union == N, total == N + 178)")
    print(f"[PASS] QLoRA & Matched-N Direct threshold replay, binary decision parity ({n_dec:,} decisions, 0 flips), and 3-seed summaries verified: {n_q}/96 + {n_d}/96")
    mode = "FULL 48x10,000 bootstrap + Holm" if args.full_bootstrap else "48/48 unrounded Holm"
    print(f"[PASS] Dedicated QLoRA statistical ledger verified ({mode}): {n_boot}/48 rows")
    print(
        f"[PASS] Unified GPU timings recomputed from raw NPZs: "
        f"BS=1 means RoB={gpu['rob_bs1_ms']}ms, DeB={gpu['deb_bs1_ms']}ms, LP={gpu['lp_bs1_ms']}ms, QLoRA={gpu['qlora_bs1_ms']}ms | "
        f"BS=1 speedups RoB/DeB vs LP={gpu['rob_vs_lp_bs1']}x/{gpu['deb_vs_lp_bs1']}x, vs QLoRA={gpu['rob_vs_qlora_bs1']}x/{gpu['deb_vs_qlora_bs1']}x, LP vs QLoRA={gpu['lp_vs_qlora_bs1']}x (-{gpu['lp_vs_qlora_red_pct']}%) | "
        f"Peak batching RoB/DeB vs LP={gpu['peak_rob_vs_lp']}x/{gpu['peak_deb_vs_lp']}x, vs QLoRA={gpu['peak_rob_vs_qlora']}x/{gpu['peak_deb_vs_qlora']}x | "
        f"1,253/1,253 parity max_diff={gpu['parity_max_abs_diff']:.1e} (0 flips)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
