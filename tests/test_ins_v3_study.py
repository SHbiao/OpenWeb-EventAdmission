"""Automated logic and boundary tests for INS V3 supervision scaling, routing, replay, hardware, and statistics."""
from __future__ import annotations

import csv
import json
import pathlib

import numpy as np
import pytest

from src.ins_study.complementarity import (
    compute_error_complementarity,
    identify_cp_pareto_frontier,
    replay_recorded_execution_route,
)
from src.ins_study.hardware import compute_batching_speedup_ratios, extract_valid_throughput
from src.ins_study.selective_routing import (
    apply_online_threshold_routing,
    combine_cascade_decisions,
    select_exact_budget_mask,
)
from src.ins_study.statistics import (
    holm_step_down,
    paired_f1_bootstrap_with_zero_pos_guard,
    summarize_paired_bootstrap_diffs,
)
from src.ins_study.supervision_scaling import (
    aggregate_three_seed_metrics,
    validate_nested_subset_manifest,
    verify_protocol_isolation,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_nested_subset_manifest_strict_nesting() -> None:
    info = validate_nested_subset_manifest(REPO_ROOT / "results/ins_supervision_scaling/subset_manifest.csv")
    assert info["strictly_nested"] is True
    assert info["sizes"] == [64, 128, 256, 513]
    assert len(info["seeds"]) == 3


def test_protocol_isolation_rejects_mixed_protocols() -> None:
    verify_protocol_isolation("supervision_scaling_protocol", "supervision_scaling_protocol")
    with pytest.raises(ValueError, match="Protocol mismatch"):
        verify_protocol_isolation("original_training_protocol", "supervision_scaling_protocol")


def test_three_seed_aggregation_and_nonfinite_guard() -> None:
    mean, sd = aggregate_three_seed_metrics([0.80, 0.82, 0.84])
    assert mean == pytest.approx(0.82)
    assert sd == pytest.approx(np.std([0.80, 0.82, 0.84], ddof=0))
    with pytest.raises(ValueError):
        aggregate_three_seed_metrics([0.80, float("nan"), 0.84])


def test_recorded_route_mask_parity_and_replay() -> None:
    npz = np.load(REPO_ROOT / "results/ins_systems_latency/live_hybrid_per_item_timings.npz", allow_pickle=False)
    for pair in ("RoB_to_DeB", "RoB_to_QwenLP", "DeB_to_QwenLP"):
        for bp in (0, 10, 25, 50, 100):
            esc = npz[f"{pair}__b{bp}__esc"]
            assert esc.shape == (2, 1253)
            assert int(np.sum(esc[0] != esc[1])) == 0
    # Synthetic boundary check for replay function
    y = np.array([1, 1, 0, 0], dtype=np.int8)
    mask = np.array([True, False, True, False])
    t0 = np.array([0, 1, 1, 0], dtype=np.int8)
    t1 = np.array([1, 0, 0, 1], dtype=np.int8)
    met = replay_recorded_execution_route(y, mask, t0, t1)
    assert met["TP"] == 2 and met["FP"] == 0 and met["F1"] == pytest.approx(1.0)
    assert met["esc_count"] == 2 and met["actual_esc_rate"] == pytest.approx(0.5)


def test_single_checkpoint_fig5_pareto_consistency() -> None:
    rows = list(csv.DictReader((REPO_ROOT / "results/ins_systems_latency/fig5_verified_latency_points.csv").open(encoding="utf-8")))
    # BGE-M3+LR Nom reference must be excluded from CP Pareto frontier
    bge_rows = [r for r in rows if r["family"] == "frozen_encoder_ref"]
    assert len(bge_rows) == 4
    assert all(int(r["eligible_for_cp_pareto"]) == 0 and int(r["on_cp_pareto_frontier"]) == 0 for r in bge_rows)
    for ds in ("Eval", "Temporal", "CrisisLexT26", "RumourEval2019_Reddit"):
        sub = [r for r in rows if r["dataset"] == ds]
        recomp = identify_cp_pareto_frontier(sub)
        assert [int(x["on_cp_pareto_frontier"]) for x in sub] == [int(x["on_cp_pareto_frontier"]) for x in recomp]


def test_offline_exact_budget_vs_online_frozen_threshold_drift() -> None:
    cal = np.linspace(0.0, 1.0, 101)
    shifted_test = np.linspace(0.5, 1.5, 100)
    m_off = select_exact_budget_mask(shifted_test, target_budget=0.30)
    m_on, act_rate, drift = apply_online_threshold_routing(cal, shifted_test, target_budget=0.30)
    assert int(m_off.sum()) == 30
    assert act_rate > 0.70 and drift > 0.40  # Online frozen threshold drifts sharply under shift
    # Verify one-way vs two-way decision distinction
    t0 = np.array([1, 1, 0, 0], dtype=np.int8)
    t1 = np.array([0, 1, 1, 0], dtype=np.int8)
    esc = np.array([False, False, True, False])
    ow = combine_cascade_decisions(esc, t0, t1, mechanism="one_way_early_reject")
    tw = combine_cascade_decisions(esc, t0, t1, mechanism="two_way_local_decision")
    assert ow.tolist() == [0, 0, 1, 0]
    assert tw.tolist() == [1, 1, 1, 0]


def test_error_complementarity_fix_break_net_identity() -> None:
    y = np.array([1, 1, 0, 0, 1, 0], dtype=np.int8)
    cheap = np.array([1, 0, 0, 1, 0, 1], dtype=np.int8)  # 2 correct, 4 wrong
    exp = np.array([0, 1, 0, 0, 0, 1], dtype=np.int8)    # fixes idx 1,3; breaks idx 0; both wrong idx 4,5
    c = compute_error_complementarity(y, cheap, exp)
    assert c["both_correct"] == 1
    assert c["both_wrong"] == 2
    assert c["fix"] == 2
    assert c["break"] == 1
    assert c["net_correction"] == c["fix"] - c["break"] == 1
    assert c["both_correct"] + c["both_wrong"] + c["fix"] + c["break"] == len(y)
    assert c["error_jaccard"] == pytest.approx(2.0 / 5.0)


def test_holm_step_down_and_finite_resampling_sensitivity() -> None:
    # Verify exact step-down monotonicity and CrisisLexT26-like boundary transition
    p_emp = [0.0, 0.0050, 0.0394, 0.50]
    p_sens = [2 * 1 / 10001, 2 * 26 / 10001, 2 * 198 / 10001, 0.50]
    h_emp = holm_step_down(p_emp)
    h_sens = holm_step_down(p_sens)
    assert h_emp[0] == 0.0 and h_sens[0] == pytest.approx(4 * 2 / 10001)
    assert h_emp[1] == pytest.approx(3 * 0.0050)
    assert h_sens[1] > h_emp[1]
    assert all(0.0 <= x <= 1.0 for x in h_sens)

    # Zero sign-flipping draws: empirical = 0.0, plus-one sensitivity = 2/(B+1)
    d_pos = np.ones(10000, dtype=np.float64)
    s = summarize_paired_bootstrap_diffs(d_pos, 0.15)
    assert s["n_min_tail"] == 0 and s["p_raw_empirical"] == 0.0
    assert s["p_raw_sensitivity"] == pytest.approx(2.0 / 10001.0)


def test_zero_positive_bootstrap_resample_boundary() -> None:
    y = np.array([1, 0, 0, 0], dtype=np.int8)
    # Draw 0 has zero positives (weight on idx 0 is 0); Draws 1..3 have positives
    W = np.array([
        [0, 2, 1, 1],
        [1, 1, 1, 1],
        [2, 1, 1, 0],
        [1, 0, 2, 1],
    ], dtype=np.float64)
    pA = [np.array([1, 0, 0, 0], dtype=np.int8)]
    pB = [np.array([0, 1, 0, 0], dtype=np.int8)]
    res = paired_f1_bootstrap_with_zero_pos_guard(y, W, pA, pB)
    assert res["B_eff"] == 3  # Draw 0 cleanly excluded, not silently treated as 0.0


def test_gpu_batching_ratios_and_oom_guard() -> None:
    rows = list(csv.DictReader((REPO_ROOT / "results/ins_systems_latency/gpu_batching_throughput.csv").open(encoding="utf-8")))
    oom = [r for r in rows if r["status"] == "OOM_NO_CPU_OFFLOAD"]
    assert len(oom) == 4
    for r in oom:
        assert extract_valid_throughput(r) is None
    # Synthetic guard: PASS row with 0 items/s must raise
    with pytest.raises(ValueError):
        extract_valid_throughput({"status": "PASS", "items_per_sec": 0.0})
    ratios = compute_batching_speedup_ratios(rows)
    assert ratios["BS8_DeB_over_Hyb"] == pytest.approx(6.9544, rel=1e-3)
    assert ratios["BS8_RoB_over_Hyb"] == pytest.approx(22.2230, rel=1e-3)
    assert ratios["BS16_DeB_over_Hyb"] == pytest.approx(5.4151, rel=1e-3)
    assert ratios["BS16_RoB_over_Hyb"] == pytest.approx(16.6241, rel=1e-3)
    assert ratios["Peak_DeB8_over_Hyb16"] == pytest.approx(6.5291, rel=1e-3)
    assert ratios["Peak_RoB8_over_Hyb16"] == pytest.approx(20.8640, rel=1e-3)


def test_ins_npz_sha256sums_all_valid() -> None:
    import hashlib
    lines = [l.strip() for l in (REPO_ROOT / "results/INS_SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 6
    for line in lines:
        exp_sha, rel = line.split(None, 1)
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing INS archive: {rel}"
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == exp_sha, f"SHA mismatch for {rel}"


def test_real_online_budget_drift_recomputed_from_dev_cal_scalars() -> None:
    from src.confcascade.calibration import select_cp_threshold
    rt_cal = np.load(REPO_ROOT / "results/ins_selective_routing/dev_cal_routing_scalars.npz", allow_pickle=False)
    ez = np.load(REPO_ROOT / "results/predictions/external_360_predictions.npz", allow_pickle=False)
    s_cal = rt_cal["dev_cal__BGE_M3_LR__score"].astype(np.float64)
    ood_cal = rt_cal["dev_cal__shared__ood_dist"].astype(np.float64)
    y_cal = rt_cal["dev_cal__y"].astype(np.int8)
    tau_cp = float(select_cp_threshold(s_cal, y_cal, alpha=0.20, delta=0.15)["threshold"])
    assert tau_cp == pytest.approx(-0.9103, abs=1e-3)

    # Verify both extremes of b=30% drift directly from scalar scores (-25.56 pp Reddit High-score; +40.00 pp CrisisLex OOD)
    m_rd = ez["datasets"] == "RumourEval2019_Reddit"
    _, r_rd, d_rd = apply_online_threshold_routing(s_cal, ez["BGE_M3_LR__score"][m_rd].astype(np.float64), 0.30)
    assert r_rd == pytest.approx(8 / 180, abs=1e-6) and d_rd == pytest.approx(8 / 180 - 0.30, abs=1e-6)

    m_cl = ez["datasets"] == "CrisisLexT26"
    _, r_cl, d_cl = apply_online_threshold_routing(ood_cal, ez["shared__ood_dist"][m_cl].astype(np.float64), 0.30)
    assert r_cl == pytest.approx(0.70, abs=1e-6) and d_cl == pytest.approx(0.40, abs=1e-6)


def test_ood_aware_score_single_item_batch_shuffle_invariance() -> None:
    from src.confcascade.calibration import select_cp_threshold
    from src.ins_study.selective_routing import compute_ood_priority_offset, routing_priority

    cfg = json.loads((REPO_ROOT / "configs/layerprobe_confcascade_config.json").read_text(encoding="utf-8"))
    ood_tau = float(cfg["shared_cascade_thresholds"]["ood_tau"])
    rt_cal = np.load(REPO_ROOT / "results/ins_selective_routing/dev_cal_routing_scalars.npz", allow_pickle=False)
    ez = np.load(REPO_ROOT / "results/predictions/external_360_predictions.npz", allow_pickle=False)
    s_cal = rt_cal["dev_cal__BGE_M3_LR__score"].astype(np.float64)
    ood_cal = rt_cal["dev_cal__shared__ood_dist"].astype(np.float64)
    y_cal = rt_cal["dev_cal__y"].astype(np.int8)
    tau_cp = float(select_cp_threshold(s_cal, y_cal, alpha=0.20, delta=0.15)["threshold"])
    c_cal = compute_ood_priority_offset(s_cal, margin_pad=110.0)
    assert c_cal == pytest.approx(123.064366, abs=1e-5)

    # Missing frozen offset must raise ValueError (prohibits test-cohort span scaling)
    with pytest.raises(ValueError, match="ood_priority_offset"):
        routing_priority("OOD-aware Score", s_cal, ood_cal, tau_cp, ood_tau)

    rng = np.random.default_rng(20260928)
    for ds in ("CrisisLexT26", "RumourEval2019_Reddit"):
        m = ez["datasets"] == ds
        s_t = ez["BGE_M3_LR__score"][m].astype(np.float64)
        d_t = ez["shared__ood_dist"][m].astype(np.float64)
        perm = rng.permutation(len(s_t))
        inv = np.argsort(perm)
        p_batch = routing_priority("OOD-aware Score", s_t, d_t, tau_cp, ood_tau, ood_priority_offset=c_cal)
        p_single = np.array([
            routing_priority("OOD-aware Score", s_t[i:i+1], d_t[i:i+1], tau_cp, ood_tau, ood_priority_offset=c_cal)[0]
            for i in range(len(s_t))
        ], dtype=np.float64)
        p_shuf = routing_priority("OOD-aware Score", s_t[perm], d_t[perm], tau_cp, ood_tau, ood_priority_offset=c_cal)[inv]
        assert np.array_equal(p_batch, p_single)
        assert np.array_equal(p_batch, p_shuf)


def test_ood_aware_score_protocol_b_corrected_counts() -> None:
    from src.confcascade.calibration import select_cp_threshold
    from src.ins_study.selective_routing import compute_ood_priority_offset, routing_priority

    cfg = json.loads((REPO_ROOT / "configs/layerprobe_confcascade_config.json").read_text(encoding="utf-8"))
    ood_tau = float(cfg["shared_cascade_thresholds"]["ood_tau"])
    rt_cal = np.load(REPO_ROOT / "results/ins_selective_routing/dev_cal_routing_scalars.npz", allow_pickle=False)
    ez = np.load(REPO_ROOT / "results/predictions/external_360_predictions.npz", allow_pickle=False)
    s_cal = rt_cal["dev_cal__BGE_M3_LR__score"].astype(np.float64)
    ood_cal = rt_cal["dev_cal__shared__ood_dist"].astype(np.float64)
    y_cal = rt_cal["dev_cal__y"].astype(np.int8)
    tau_cp = float(select_cp_threshold(s_cal, y_cal, alpha=0.20, delta=0.15)["threshold"])
    c_cal = compute_ood_priority_offset(s_cal, margin_pad=110.0)
    p_cal = routing_priority("OOD-aware Score", s_cal, ood_cal, tau_cp, ood_tau, ood_priority_offset=c_cal)

    # b=5% corrected escalations: CrisisLexT26=20 (was 3), Reddit=15 (was 1); b=30% unchanged (81 and 38)
    for ds, exp5, exp30 in [("CrisisLexT26", 20, 81), ("RumourEval2019_Reddit", 15, 38)]:
        m = ez["datasets"] == ds
        p_t = routing_priority(
            "OOD-aware Score",
            ez["BGE_M3_LR__score"][m].astype(np.float64),
            ez["shared__ood_dist"][m].astype(np.float64),
            tau_cp,
            ood_tau,
            ood_priority_offset=c_cal,
        )
        m5, _, _ = apply_online_threshold_routing(p_cal, p_t, 0.05)
        m30, _, _ = apply_online_threshold_routing(p_cal, p_t, 0.30)
        assert int(m5.sum()) == exp5
        assert int(m30.sum()) == exp30


def test_online_random_bernoulli_and_restored_csvs() -> None:
    from src.ins_study.selective_routing import apply_online_random_routing

    m1, r1, d1 = apply_online_random_routing(180, 0.30, np.random.default_rng(20260928 + 77))
    assert m1.shape == (180,) and m1.dtype == bool
    assert d1 == pytest.approx(r1 - 0.30, abs=1e-12)

    clean = {r["method"]: r for r in csv.DictReader((REPO_ROOT / "results/cleaning_robustness.csv").open(encoding="utf-8"))}
    assert len(clean) == 12
    assert float(clean["EVENTX-RoBERTa (Calibrated)"]["F1_delta_pp"]) == pytest.approx(0.42553, abs=1e-4)
    assert float(clean["BGE-M3 + LR"]["F1_delta_pp"]) == pytest.approx(-0.34780, abs=1e-4)

    drift = {r["method"]: r for r in csv.DictReader((REPO_ROOT / "results/same_source_drift.csv").open(encoding="utf-8"))}
    assert len(drift) == 14
    assert float(drift["ConfCascade-Probe (6-LLM, CP)"]["delta_FPR_pp"]) == pytest.approx(0.05, abs=1e-2)
