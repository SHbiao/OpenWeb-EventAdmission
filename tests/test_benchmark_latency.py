"""Comprehensive CPU interface, manifest integrity, warmup protocol, and frozen parity tests
for scripts/benchmark_latency.py.

Scope: Exercises real scripts/fit.py bundle serialization (.json + .ood.npz with E_fit_l2),
real configs/prompts.json and configs/latency_protocol.json validation, public dehydrated
manifest enforcement (duplicate/missing/reordered/cross-split IDs, simultaneous text+hash
tampering, structural metadata drift), exact 10-item historical DEV Fit warmup ordering,
ID-aligned frozen prediction comparison, official BGE-M3 + LR scoring, Tier-0 early rejection,
escalation, OOD forced escalation, ConfCascade.score() fusion, CP thresholding, 2-round
aggregation, separated status flags, and debug-mode guarantees.
Does NOT substitute for live GPU hardware timing.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

from scripts.benchmark_latency import (
    canonical_text_sha256,
    check_gpu_residency,
    execute_paired_benchmark_rounds,
    load_formal_stream_and_warmup,
    load_frozen_reference_predictions,
    load_latency_protocol,
    load_model_bundle,
    load_verified_records,
    score_confcascade_step,
    score_tier0_and_route,
    summarize_paired_rounds,
    validate_prompts_config,
)
from src.baselines.fusion import compute_oof_bge_scores, fit_bge_lr_head, score_bge_lr_head
from src.confcascade.calibration import apply_threshold, select_cp_threshold, select_nominal_threshold
from src.confcascade.cascade import ConfCascade, OODGuard
from src.layerprobe.probe import LayerProbe

REPO_ROOT = Path(__file__).resolve().parents[1]

HISTORICAL_WARMUP_IDS = [
    "EA-CORE-0009",
    "EA-CORE-0015",
    "EA-CORE-0023",
    "EA-CORE-0044",
    "EA-CORE-0045",
    "EA-CORE-0001",
    "EA-CORE-0002",
    "EA-CORE-0003",
    "EA-CORE-0004",
    "EA-CORE-0005",
]


@pytest.fixture()
def fitted_bundle_path(tmp_path: Path) -> Path:
    """Build a genuine scripts/fit.py-format bundle (.json + .ood.npz containing ONLY E_fit_l2)."""
    rng = np.random.default_rng(20260928)
    n_fit, n_cal, d_bge, d_hs = 120, 60, 16, 24
    y_fit = np.array([1] * 30 + [0] * 90, dtype=np.int8)
    y_cal = np.array([1] * 20 + [0] * 40, dtype=np.int8)

    X_fit_bge = rng.normal(size=(n_fit, d_bge)).astype(np.float32)
    X_fit_bge[:30, 0] += 2.2
    X_fit_bge /= np.linalg.norm(X_fit_bge, axis=1, keepdims=True)

    X_cal_bge = rng.normal(size=(n_cal, d_bge)).astype(np.float32)
    X_cal_bge[:20, 0] += 2.2
    X_cal_bge /= np.linalg.norm(X_cal_bge, axis=1, keepdims=True)

    H_fit = rng.normal(size=(n_fit, d_hs)).astype(np.float32)
    H_fit[:30, 0] += 2.8
    H_cal = rng.normal(size=(n_cal, d_hs)).astype(np.float32)
    H_cal[:20, 0] += 2.8

    bge_head = fit_bge_lr_head(X_fit_bge, y_fit, C=0.01)
    s_bge_oof = compute_oof_bge_scores(X_fit_bge, y_fit, C=0.01, seed=20260928)
    s_bge_cal = score_bge_lr_head(X_cal_bge, bge_head)
    ood_guard = OODGuard.fit(X_fit_bge, k=5, percentile=95.0)

    lp, oof_lp, _ = LayerProbe.fit_with_cv({20: H_fit}, y_fit, C_grid=(0.01, 0.1), seed=20260928)
    lp_cal = lp.score(H_cal)

    cc = ConfCascade.fit_from_oof(s_bge_oof, oof_lp, y_fit, s_bge_cal, X_cal_bge, y_cal, ood_guard=ood_guard)
    rt_cal = cc.route(s_bge_cal, X_cal_bge)
    cc_cal = cc.score(s_bge_cal, lp_cal, rt_cal["escalate_flag"])

    bundle = {
        "backbone": "Qwen2.5-7B",
        "seed": 20260928,
        "alpha": 0.20,
        "delta": 0.15,
        "bge_head": bge_head,
        "layerprobe": lp.to_dict(),
        "confcascade_probe": cc.to_dict(),
        "operating_points": {
            "LayerProbe_Nom": select_nominal_threshold(lp_cal, y_cal, alpha=0.20),
            "ConfCascade_Probe_CP": select_cp_threshold(cc_cal, y_cal, alpha=0.20, delta=0.15),
        },
    }
    bpath = tmp_path / "bundle_Qwen2_5_7B.json"
    bpath.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    # Exact fit.py contract: .ood.npz saves ONLY E_fit_l2
    np.savez_compressed(bpath.with_suffix(".ood.npz"), E_fit_l2=ood_guard.E_fit_l2)
    return bpath


def _write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@pytest.fixture()
def synthetic_manifest_pair(tmp_path: Path):
    """Create a synthetic public dehydrated manifest + matching reconstructed local dataset pair."""
    pub_dir = tmp_path / "public_data"
    loc_dir = tmp_path / "local_data"

    def make_split(rel: str, ids: List[str], dataset_name: str):
        pub_rows, loc_rows = [], []
        for idx, pid in enumerate(ids):
            txt = f"Synthetic event report text for {pid} in {dataset_name} index {idx}."
            sha = canonical_text_sha256(txt)
            meta = {
                "id": pid,
                "dataset": dataset_name,
                "published_utc": f"2026-10-01T00:{idx % 60:02d}:00Z",
                "is_reply": bool(idx % 3 == 0),
                "is_quote": bool(idx % 5 == 0),
                "has_media": bool(idx % 2 == 0),
                "text_sha256": sha,
            }
            pub_rows.append({**meta, "admission_label": idx % 2, "text": None})
            loc_rows.append({**meta, "text": txt, "text_verified": True})
        _write_jsonl(pub_dir / rel, pub_rows)
        _write_jsonl(loc_dir / rel, loc_rows)
        return pub_rows, loc_rows

    make_split("core/dev_fit.jsonl", HISTORICAL_WARMUP_IDS + ["EA-CORE-0099"], "dev_fit")
    make_split("core/eval.jsonl", ["EA-E-1", "EA-E-2", "EA-E-3"], "Eval")
    make_split("core/temporal.jsonl", ["EA-T-1", "EA-T-2"], "Temporal")
    make_split("external/crisislext26.jsonl", ["EA-CL-1", "EA-CL-2"], "CrisisLexT26")
    make_split("external/rumoureval_reddit.jsonl", ["EA-RD-1", "EA-RD-2"], "RumourEval2019_Reddit")

    proto = {
        "protocol_version": "test",
        "total_stream_items": 9,
        "stream_specs": [
            {"dataset": "Eval", "rel_path": "core/eval.jsonl", "expected_n": 3},
            {"dataset": "Temporal", "rel_path": "core/temporal.jsonl", "expected_n": 2},
            {"dataset": "CrisisLexT26", "rel_path": "external/crisislext26.jsonl", "expected_n": 2},
            {"dataset": "RumourEval2019_Reddit", "rel_path": "external/rumoureval_reddit.jsonl", "expected_n": 2},
        ],
        "warmup": {
            "rel_path": "core/dev_fit.jsonl",
            "expected_n": 10,
            "public_ids": HISTORICAL_WARMUP_IDS,
        },
    }
    proto_path = tmp_path / "latency_protocol_test.json"
    proto_path.write_text(json.dumps(proto, indent=2), encoding="utf-8")
    return pub_dir, loc_dir, proto_path


# ---------------------------------------------------------------------------
# Existing v4 Interface Tests (Cases A-J preserved)
# ---------------------------------------------------------------------------

def test_A_load_fit_bundle_and_ood_npz(fitted_bundle_path: Path):
    loaded = load_model_bundle(fitted_bundle_path)
    assert loaded["backbone"] == "Qwen2.5-7B"
    assert isinstance(loaded["layerprobe"], LayerProbe)
    assert isinstance(loaded["confcascade"], ConfCascade)
    assert loaded["E_fit_l2"].shape == (120, 16)
    assert "coef" in loaded["bge_head"]


def test_B_validate_prompts_json_keys():
    prompts_cfg = json.loads((REPO_ROOT / "configs/prompts.json").read_text(encoding="utf-8"))
    validated = validate_prompts_config(prompts_cfg)
    assert set(validated.keys()) == {"system_binary", "direct_prompt", "display_evidence_template"}
    with pytest.raises(KeyError):
        validate_prompts_config({"system_binary": "ok"})


def test_C_D_E_F_bge_scoring_and_tier0_routing(fitted_bundle_path: Path):
    loaded = load_model_bundle(fitted_bundle_path)
    cc: ConfCascade = loaded["confcascade"]
    bge_head = loaded["bge_head"]
    E_fit = loaded["E_fit_l2"]

    in_dom_vec = E_fit[60:61].copy()
    direct_s0 = score_bge_lr_head(in_dom_vec, bge_head)
    rt = score_tier0_and_route(in_dom_vec, bge_head, cc)
    assert np.allclose(rt["s0"], direct_s0, atol=0.0)

    cc.tau_reject = float(rt["s0"][0]) + 1.0
    rt_early = score_tier0_and_route(in_dom_vec, bge_head, cc)
    assert int(rt_early["ood_flag"][0]) == 0
    assert int(rt_early["early_reject_flag"][0]) == 1
    assert int(rt_early["escalate_flag"][0]) == 0

    cc.tau_reject = float(rt["s0"][0]) - 1.0
    rt_esc = score_tier0_and_route(in_dom_vec, bge_head, cc)
    assert int(rt_esc["early_reject_flag"][0]) == 0
    assert int(rt_esc["escalate_flag"][0]) == 1

    cc.tau_reject = 1e9
    cc.ood_guard.tau_ood = -1.0
    rt_ood = score_tier0_and_route(in_dom_vec, bge_head, cc)
    assert int(rt_ood["ood_flag"][0]) == 1
    assert int(rt_ood["escalate_flag"][0]) == 1
    assert int(rt_ood["early_reject_flag"][0]) == 0


def test_G_H_confcascade_score_and_cp_threshold(fitted_bundle_path: Path):
    loaded = load_model_bundle(fitted_bundle_path)
    cc: ConfCascade = loaded["confcascade"]
    tau_cp = loaded["tau_cc_cp"]

    s0 = np.array([-6.0, 2.5, 0.1], dtype=np.float64)
    s2 = np.array([0.0, 3.0, -1.5], dtype=np.float64)
    esc = np.array([0, 1, 1], dtype=np.int8)

    scores, preds = score_confcascade_step(s0, s2, esc, cc, tau_cp)
    ref_scores = cc.score(s0, s2, esc)
    assert scores.shape == (3,) and preds.shape == (3,)
    assert np.allclose(scores, ref_scores, atol=0.0)
    expected_early = 0.05 / (1.0 + np.exp(6.0))
    assert np.isclose(scores[0], expected_early, rtol=1e-12)
    assert np.array_equal(preds, apply_threshold(scores, tau_cp))


def test_I_two_round_summary_and_gpu_residency_guard():
    items = [
        {"id": "EA-1", "dataset": "Eval"},
        {"id": "EA-2", "dataset": "Eval"},
        {"id": "EA-3", "dataset": "Temporal"},
        {"id": "EA-4", "dataset": "Temporal"},
    ]
    r1_lp = {"total_ms": np.array([200.0, 200.0, 200.0, 200.0]), "scores": np.array([0.9, 0.1, 0.8, 0.1]), "preds": np.array([1, 0, 1, 0], dtype=np.int8)}
    r2_lp = {"total_ms": np.array([220.0, 180.0, 210.0, 190.0]), "scores": np.array([0.9, 0.1, 0.8, 0.1]), "preds": np.array([1, 0, 1, 0], dtype=np.int8)}
    r1_cc = {"total_ms": np.array([210.0, 15.0, 210.0, 10.0]), "scores": np.array([0.9, 0.01, 0.8, 0.01]), "preds": np.array([1, 0, 1, 0], dtype=np.int8), "early_reject": np.array([0, 1, 0, 1], dtype=np.int8), "ood_flag": np.array([0, 0, 1, 0], dtype=np.int8)}
    r2_cc = {"total_ms": np.array([210.0, 15.0, 210.0, 10.0]), "scores": np.array([0.9, 0.01, 0.8, 0.01]), "preds": np.array([1, 0, 1, 0], dtype=np.int8), "early_reject": np.array([0, 1, 0, 1], dtype=np.int8), "ood_flag": np.array([0, 0, 1, 0], dtype=np.int8)}

    s_dbg = summarize_paired_rounds(items, r1_lp, r2_lp, r1_cc, r2_cc, backbone="Qwen2.5-7B", mode="debug", all_hash_verified=True)
    assert s_dbg["formal_paper_reproduction"] is False
    assert s_dbg["status"]["protocol_completed"] is False
    assert s_dbg["n_items"] == 4 and s_dbg["n_executions"] == 16
    assert s_dbg["per_dataset"]["Eval"]["early_reject_rate"] == 0.5
    assert np.isclose(s_dbg["per_dataset"]["Eval"]["lp_mean_ms"], 200.0)
    assert np.isclose(s_dbg["per_dataset"]["Eval"]["cc_mean_ms"], 112.5)
    assert s_dbg["consistency"]["round_to_round_route_mismatches"] == 0

    class DummyOffloadModel:
        hf_device_map = {"layer0": 0, "layer1": "cpu"}

    with pytest.raises(RuntimeError):
        check_gpu_residency(DummyOffloadModel(), mode="formal")
    res_dbg = check_gpu_residency(DummyOffloadModel(), mode="debug")
    assert res_dbg["all_gpu_resident"] is False


def test_J_unverified_hash_rejected_for_formal(tmp_path: Path):
    good_text = "A magnitude 6.4 earthquake struck the coastal prefecture."
    bad_file = tmp_path / "sample.jsonl"
    rec = {
        "id": "EA-TEST-1",
        "text": "EDITED TEXT THAT DOES NOT MATCH",
        "text_sha256": canonical_text_sha256(good_text),
        "text_verified": False,
        "published_utc": "2026-10-04T00:00:00Z",
        "is_reply": False,
        "is_quote": False,
        "has_media": False,
    }
    bad_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_verified_records(bad_file, allow_unverified=False)

    rows, all_ver = load_verified_records(bad_file, allow_unverified=True)
    assert len(rows) == 1 and all_ver is False


# ---------------------------------------------------------------------------
# New v4.1 Regression Tests (Manifest Integrity, Warmup, Frozen Parity, Modes)
# ---------------------------------------------------------------------------

def test_K_duplicate_public_id_rejected(synthetic_manifest_pair):
    pub_dir, loc_dir, proto_path = synthetic_manifest_pair
    eval_path = loc_dir / "core/eval.jsonl"
    rows = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows[1] = dict(rows[0])  # duplicate ID EA-E-1
    _write_jsonl(eval_path, rows)

    with pytest.raises(ValueError, match="Duplicate public ID"):
        load_formal_stream_and_warmup(loc_dir, public_data_dir=pub_dir, protocol_path=proto_path)

    # Also verify direct in-memory summarize_paired_rounds rejects 1,253 duplicated IDs as formal
    dup_items = [{"id": "EA-CORE-0692", "dataset": "Eval"}] * 564 + [
        {"id": "EA-CORE-1256", "dataset": "Temporal"}
    ] * 329 + [{"id": "EA-EXT-CL-001", "dataset": "CrisisLexT26"}] * 180 + [
        {"id": "EA-EXT-RD-001", "dataset": "RumourEval2019_Reddit"}
    ] * 180
    z_ms = np.ones(1253, dtype=np.float64)
    z_sc = np.zeros(1253, dtype=np.float64)
    p0 = np.zeros(1253, dtype=np.int8)
    p1 = np.ones(1253, dtype=np.int8)
    summary = summarize_paired_rounds(
        items=dup_items,
        r1_lp={"total_ms": z_ms, "scores": z_sc, "preds": p0},
        r2_lp={"total_ms": z_ms, "scores": z_sc, "preds": p1},
        r1_cc={"total_ms": z_ms, "scores": z_sc, "preds": p0, "early_reject": p0, "ood_flag": p0},
        r2_cc={"total_ms": z_ms, "scores": z_sc, "preds": p1, "early_reject": p1, "ood_flag": p0},
        backbone="Qwen2.5-7B",
        mode="formal",
        all_hash_verified=True,
        input_manifest_verified=True,
        warmup_verified=True,
        warmup_n=10,
    )
    assert summary["formal_paper_reproduction"] is False
    assert summary["status"]["protocol_completed"] is False
    assert summary["status"]["input_integrity_verified"] is False
    assert summary["status"]["round_consistency_verified"] is False
    assert summary["status"]["frozen_reference_compared"] is False
    assert summary["consistency"]["round_to_round_lp_pred_mismatches"] == 1253
    assert summary["consistency"]["round_to_round_cc_pred_mismatches"] == 1253
    assert summary["consistency"]["round_to_round_route_mismatches"] == 1253


def test_L_missing_id_and_order_mismatch_rejected(synthetic_manifest_pair):
    pub_dir, loc_dir, proto_path = synthetic_manifest_pair
    eval_path = loc_dir / "core/eval.jsonl"
    orig_rows = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Missing ID
    _write_jsonl(eval_path, orig_rows[:-1])
    with pytest.raises(ValueError, match="Public ID set mismatch"):
        load_formal_stream_and_warmup(loc_dir, public_data_dir=pub_dir, protocol_path=proto_path)

    # Reordered IDs
    _write_jsonl(eval_path, [orig_rows[1], orig_rows[0], orig_rows[2]])
    with pytest.raises(ValueError, match="order mismatch"):
        load_formal_stream_and_warmup(loc_dir, public_data_dir=pub_dir, protocol_path=proto_path)


def test_M_cross_split_substitution_rejected(synthetic_manifest_pair):
    pub_dir, loc_dir, proto_path = synthetic_manifest_pair
    eval_path = loc_dir / "core/eval.jsonl"
    temp_path = loc_dir / "core/temporal.jsonl"
    eval_rows = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    temp_rows = [json.loads(l) for l in temp_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Substitute a Temporal item into Eval
    eval_rows[-1] = temp_rows[0]
    _write_jsonl(eval_path, eval_rows)
    with pytest.raises(ValueError, match="Public ID set mismatch"):
        load_formal_stream_and_warmup(loc_dir, public_data_dir=pub_dir, protocol_path=proto_path)


def test_N_simultaneous_text_and_local_hash_tampering_caught(synthetic_manifest_pair):
    pub_dir, loc_dir, proto_path = synthetic_manifest_pair
    eval_path = loc_dir / "core/eval.jsonl"
    rows = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Tamper BOTH text AND the JSONL's self-reported text_sha256 so local self-check would pass
    tampered_text = "Completely altered text with self-consistent forged sha256."
    rows[0]["text"] = tampered_text
    rows[0]["text_sha256"] = canonical_text_sha256(tampered_text)
    rows[0]["text_verified"] = True
    _write_jsonl(eval_path, rows)

    # Must still fail against the trusted public dehydrated manifest
    with pytest.raises(ValueError, match="canonical text_sha256 mismatch"):
        load_formal_stream_and_warmup(loc_dir, public_data_dir=pub_dir, protocol_path=proto_path)


def test_O_structural_metadata_mismatch_caught(synthetic_manifest_pair):
    pub_dir, loc_dir, proto_path = synthetic_manifest_pair
    eval_path = loc_dir / "core/eval.jsonl"
    rows = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Flip is_reply while leaving text and text_sha256 intact
    rows[0]["is_reply"] = not rows[0]["is_reply"]
    _write_jsonl(eval_path, rows)
    with pytest.raises(ValueError, match="is_reply mismatch"):
        load_formal_stream_and_warmup(loc_dir, public_data_dir=pub_dir, protocol_path=proto_path)

    # Restore is_reply, tamper published_utc
    rows[0]["is_reply"] = not rows[0]["is_reply"]
    rows[0]["published_utc"] = "1999-01-01T00:00:00Z"
    _write_jsonl(eval_path, rows)
    with pytest.raises(ValueError, match="published_utc mismatch"):
        load_formal_stream_and_warmup(loc_dir, public_data_dir=pub_dir, protocol_path=proto_path)


def test_P_frozen_reference_aligned_by_public_id():
    # Build complete 1,253-item public stream list from repository dehydrated data/
    protocol = load_latency_protocol()
    items = []
    for spec in protocol["stream_specs"]:
        ds = spec["dataset"]
        rows = [json.loads(l) for l in (REPO_ROOT / "data" / spec["rel_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            items.append({"id": r["id"], "dataset": ds})
    assert len(items) == 1253

    ref_ordered = load_frozen_reference_predictions(items, "Qwen2.5-7B")
    assert len(ref_ordered["lp_preds"]) == 1253
    assert len(ref_ordered["cc_preds"]) == 1253
    assert len(ref_ordered["early_reject"]) == 1253

    # Verify strict ID alignment by reversing a subset across all 4 datasets
    probe_idx = [0, 563, 564, 892, 893, 1072, 1073, 1252]
    rev_items = [items[i] for i in reversed(probe_idx)]
    ref_rev = load_frozen_reference_predictions(rev_items, "Qwen2.5-7B")
    for k, orig_i in enumerate(reversed(probe_idx)):
        assert ref_rev["item_ids"][k] == items[orig_i]["id"]
        assert ref_rev["lp_preds"][k] == ref_ordered["lp_preds"][orig_i]
        assert ref_rev["cc_preds"][k] == ref_ordered["cc_preds"][orig_i]
        assert ref_rev["early_reject"][k] == ref_ordered["early_reject"][orig_i]

    # Verify cross-dataset mismatch detection on frozen reference lookup
    with pytest.raises(ValueError, match="dataset mismatch"):
        load_frozen_reference_predictions([{"id": items[0]["id"], "dataset": "Temporal"}], "Qwen2.5-7B")


def test_Q_formal_entry_executes_exact_warmup_order_and_frozen_comparison():
    protocol = load_latency_protocol()
    items = []
    for spec in protocol["stream_specs"]:
        ds = spec["dataset"]
        rows = [json.loads(l) for l in (REPO_ROOT / "data" / spec["rel_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            items.append({"id": r["id"], "dataset": ds})
    warmup_items = [{"id": wid, "dataset": "DEV_Fit_Warmup"} for wid in protocol["warmup"]["public_ids"]]
    frozen_ref = load_frozen_reference_predictions(items, "Qwen2.5-7B")

    call_log: List[tuple] = []

    def fake_lp(batch):
        call_log.append(("LP", len(batch), batch[0]["id"]))
        n = len(batch)
        if n == len(items):
            preds = frozen_ref["lp_preds"].copy()
        else:
            preds = np.zeros(n, dtype=np.int8)
        return {"total_ms": np.full(n, 220.0), "scores": preds.astype(np.float64), "preds": preds}

    def fake_cc(batch):
        call_log.append(("CC", len(batch), batch[0]["id"]))
        n = len(batch)
        if n == len(items):
            preds = frozen_ref["cc_preds"].copy()
            er = frozen_ref["early_reject"].copy()
            # Simulate 1 genuine hardware boundary routing flip (must be reported honestly, never overridden)
            er[0] = 1 - er[0]
        else:
            preds = np.zeros(n, dtype=np.int8)
            er = np.zeros(n, dtype=np.int8)
        return {
            "total_ms": np.full(n, 180.0),
            "scores": preds.astype(np.float64),
            "preds": preds,
            "early_reject": er,
            "ood_flag": np.zeros(n, dtype=np.int8),
        }

    summary = execute_paired_benchmark_rounds(
        items=items,
        warmup_items=warmup_items,
        run_lp_fn=fake_lp,
        run_cc_fn=fake_cc,
        backbone="Qwen2.5-7B",
        mode="formal",
        all_hash_verified=True,
        input_manifest_verified=True,
        warmup_verified=True,
        frozen_ref=frozen_ref,
        get_peak_vram_gb=lambda: 9.5,
    )

    # Exact historical execution order: R1(LP_w, LP, CC_w, CC), R2(CC_w, CC, LP_w, LP)
    assert call_log == [
        ("LP", 10, "EA-CORE-0009"),
        ("LP", 1253, items[0]["id"]),
        ("CC", 10, "EA-CORE-0009"),
        ("CC", 1253, items[0]["id"]),
        ("CC", 10, "EA-CORE-0009"),
        ("CC", 1253, items[0]["id"]),
        ("LP", 10, "EA-CORE-0009"),
        ("LP", 1253, items[0]["id"]),
    ]
    # Warmup excluded from item count and execution count
    assert summary["n_items"] == 1253
    assert summary["warmup_items_excluded"] == 10
    assert summary["n_executions"] == 5012
    # Status flags properly separated: protocol completed & compared, exact match is False due to 1 route diff
    assert summary["status"]["protocol_completed"] is True
    assert summary["status"]["input_integrity_verified"] is True
    assert summary["status"]["round_consistency_verified"] is True
    assert summary["status"]["frozen_reference_compared"] is True
    assert summary["status"]["frozen_reference_exact_match"] is False
    assert summary["consistency"]["frozen_lp_pred_mismatches"] == 0
    assert summary["consistency"]["frozen_cc_pred_mismatches"] == 0
    assert summary["consistency"]["frozen_route_mismatches"] == 1
    assert summary["formal_paper_reproduction"] is True


def test_R_round_inconsistency_recorded_and_blocks_formal():
    protocol = load_latency_protocol()
    items = []
    for spec in protocol["stream_specs"]:
        ds = spec["dataset"]
        rows = [json.loads(l) for l in (REPO_ROOT / "data" / spec["rel_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            items.append({"id": r["id"], "dataset": ds})
    frozen_ref = load_frozen_reference_predictions(items, "Qwen2.5-7B")
    n = len(items)
    r1_lp = {"total_ms": np.full(n, 200.0), "scores": np.zeros(n), "preds": frozen_ref["lp_preds"].copy()}
    r2_lp = {"total_ms": np.full(n, 200.0), "scores": np.zeros(n), "preds": frozen_ref["lp_preds"].copy()}
    r2_lp["preds"][5] = 1 - r2_lp["preds"][5]

    r1_cc = {"total_ms": np.full(n, 150.0), "scores": np.zeros(n), "preds": frozen_ref["cc_preds"].copy(), "early_reject": frozen_ref["early_reject"].copy(), "ood_flag": np.zeros(n, dtype=np.int8)}
    r2_cc = {"total_ms": np.full(n, 150.0), "scores": np.zeros(n), "preds": frozen_ref["cc_preds"].copy(), "early_reject": frozen_ref["early_reject"].copy(), "ood_flag": np.zeros(n, dtype=np.int8)}
    r2_cc["early_reject"][10] = 1 - r2_cc["early_reject"][10]
    r2_cc["preds"][12] = 1 - r2_cc["preds"][12]

    summary = summarize_paired_rounds(
        items, r1_lp, r2_lp, r1_cc, r2_cc,
        backbone="Qwen2.5-7B", mode="formal",
        all_hash_verified=True, input_manifest_verified=True, warmup_verified=True, warmup_n=10,
        frozen_ref=frozen_ref,
    )
    assert summary["consistency"]["round_to_round_lp_pred_mismatches"] == 1
    assert summary["consistency"]["round_to_round_cc_pred_mismatches"] == 1
    assert summary["consistency"]["round_to_round_route_mismatches"] == 1
    assert summary["status"]["round_consistency_verified"] is False
    assert summary["status"]["frozen_reference_exact_match"] is False
    assert summary["formal_paper_reproduction"] is False


def test_S_formal_warmup_ids_match_historical_protocol_and_public_dev_fit():
    protocol = load_latency_protocol()
    assert protocol["warmup"]["public_ids"] == HISTORICAL_WARMUP_IDS
    assert len(protocol["warmup"]["public_ids"]) == 10
    assert protocol["warmup"]["composition"] == {"expected_early_reject": 5, "expected_escalate": 5}

    dev_fit_ids = {
        json.loads(l)["id"]
        for l in (REPO_ROOT / "data/core/dev_fit.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    test_ids = set()
    for spec in protocol["stream_specs"]:
        for l in (REPO_ROOT / "data" / spec["rel_path"]).read_text(encoding="utf-8").splitlines():
            if l.strip():
                test_ids.add(json.loads(l)["id"])

    assert set(HISTORICAL_WARMUP_IDS).issubset(dev_fit_ids)
    assert set(HISTORICAL_WARMUP_IDS).isdisjoint(test_ids)
    assert len(test_ids) == 1253


def test_T_debug_mode_never_claims_formal_reproduction():
    protocol = load_latency_protocol()
    items = []
    for spec in protocol["stream_specs"]:
        ds = spec["dataset"]
        rows = [json.loads(l) for l in (REPO_ROOT / "data" / spec["rel_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            items.append({"id": r["id"], "dataset": ds})
    frozen_ref = load_frozen_reference_predictions(items, "Qwen2.5-7B")
    n = len(items)
    lp = {"total_ms": np.full(n, 200.0), "scores": np.zeros(n), "preds": frozen_ref["lp_preds"].copy()}
    cc = {"total_ms": np.full(n, 150.0), "scores": np.zeros(n), "preds": frozen_ref["cc_preds"].copy(), "early_reject": frozen_ref["early_reject"].copy(), "ood_flag": np.zeros(n, dtype=np.int8)}

    # Even with all 1,253 verified items and exact frozen match, mode='debug' MUST NEVER claim formal reproduction
    s_dbg = summarize_paired_rounds(
        items, lp, lp, cc, cc,
        backbone="Qwen2.5-7B", mode="debug",
        all_hash_verified=True, input_manifest_verified=True, warmup_verified=True, warmup_n=10,
        frozen_ref=frozen_ref,
    )
    assert s_dbg["status"]["protocol_completed"] is False
    assert s_dbg["formal_paper_reproduction"] is False
    assert s_dbg["status"]["frozen_reference_compared"] is True
    assert s_dbg["status"]["frozen_reference_exact_match"] is True


def test_U_downstream_loss_decomposition_csv_integrity():
    csv_path = REPO_ROOT / "results/downstream_loss_decomposition.csv"
    assert csv_path.exists()
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    macro_rows = [r for r in rows if r["panel"] == "crisis_macro_policy"]
    info_rows = [r for r in rows if r["panel"] == "infotype_doc_counts_ccp_cp"]
    assert len(macro_rows) == 10
    assert len(info_rows) == 6

    ccp = [r for r in macro_rows if r["policy_or_info_type"] == "ConfCascade-Probe (CP)"][0]
    assert ccp["retained_pct"] == "82.10"
    assert ccp["total_loss_pp"] == "17.90"
    assert ccp["task_boundary_loss_pp"] == "11.70"
    assert ccp["model_error_loss_pp"] == "6.20"
    assert ccp["boundary_share_pct"] == "65.37"
    assert ccp["boundary_share_ci95_lo"] == "46.22"
    assert ccp["boundary_share_ci95_hi"] == "85.47"
    assert int(ccp["valid_B_share"]) == 10000

    assert sum(int(r["n_informative_docs"]) for r in info_rows) == 90
    assert sum(int(r["n_admit_gold_0"]) for r in info_rows) == 22
    # Displayed 2-dp category means sum to 10.49 (exact unrounded 6-backbone mean = 63/6 = 10.50)
    assert np.isclose(sum(float(r["avg_dropped_boundary_docs_6bb"]) for r in info_rows), 10.49, atol=1e-6)
    assert np.isclose(sum(float(r["avg_dropped_error_docs_6bb"]) for r in info_rows), 6.00, atol=1e-6)
