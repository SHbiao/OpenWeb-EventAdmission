"""Hardened regression tests for QLoRA protocol fidelity, real manifest loading, strict budgets, and GPU timing recomputation."""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import benchmark_unified_4model_gpu as bgpu  # noqa: E402
from scripts import reproduce_qlora_study as rqs  # noqa: E402
from scripts import train_qlora_strict_cv as tq  # noqa: E402

QLORA_DIR = REPO_ROOT / "results" / "qlora_study"
SCALE_DIR = REPO_ROOT / "results" / "ins_supervision_scaling"
DATA_DIR = REPO_ROOT / "data"


def test_real_manifest_and_split_loading_interface():
    """Public train_qlora_strict_cv loads the real shipped subset_manifest.csv and all 6 JSONL splits."""
    idx_map, id_map, group_map = tq.load_subset_manifest(SCALE_DIR / "subset_manifest.csv")
    splits = tq.load_hydrated_splits(DATA_DIR, verify_texts=False)
    assert len(splits["dev_fit"]) == 513
    assert len(splits["dev_cal"]) == 178
    assert len(splits["eval"]) == 564
    assert len(splits["temporal"]) == 329
    assert len(splits["crisislext26"]) == 180
    assert len(splits["rumoureval_reddit"]) == 180

    dev_fit_ids = [r["id"] for r in splits["dev_fit"]]
    cal_ids = [r["id"] for r in splits["dev_cal"]]
    for seed in (20260928, 20260929, 20260930):
        for n_val in (64, 128, 256):
            idxs = idx_map[(n_val, seed)]
            pids = id_map[(n_val, seed)]
            assert len(idxs) == n_val and len(pids) == n_val
            assert [dev_fit_ids[i] for i in idxs] == pids
            tq.verify_strict_budget_invariant(pids, pids, n_val, cal_ids)
    assert len(group_map) > 0

    # Negative check: leaking one outside index into CV must raise AssertionError
    s64 = id_map[(64, 20260928)]
    outside_id = next(x for x in dev_fit_ids if x not in set(s64))
    with pytest.raises(AssertionError):
        tq.verify_strict_budget_invariant(s64, s64 + [outside_id], 64, cal_ids)


def test_qlora_public_script_protocol_parity():
    """Verify train_qlora_strict_cv.py and benchmark_unified_4model_gpu.py match the actual executed QLoRA protocol."""
    assert tq.QLORA_LR_GRID == (1e-4, 2e-4)
    assert tq.QLORA_EPOCH_GRIDS == {64: (3, 5), 128: (3, 5), 256: (2, 3, 4), 513: (2, 3, 4)}
    assert tq.QLORA_GRAD_ACCUM == 8
    assert tq.QLORA_MAX_TOKENS == 4096
    assert tq.QLORA_HEAD_TOKENS == 3584
    assert tq.QLORA_TAIL_TOKENS == 512

    # Truncation behavior: <= 4096 unchanged, > 4096 keeps head 3584 + tail 512
    short = list(range(100))
    assert tq.truncate_head_tail(short) == short
    long_seq = list(range(5000))
    trunc = tq.truncate_head_tail(long_seq)
    assert len(trunc) == 4096
    assert trunc[:3584] == list(range(3584))
    assert trunc[3584:] == list(range(5000 - 512, 5000))

    # Source-level architectural parity (CAUSAL_LM + full-vocab CE + linear warmup, NOT SeqCls/cosine)
    src_train = inspect.getsource(tq)
    assert "AutoModelForCausalLM" in src_train
    assert 'task_type="CAUSAL_LM"' in src_train
    assert "F.cross_entropy" in src_train
    assert "get_linear_schedule_with_warmup" in src_train
    assert "AutoModelForSequenceClassification" not in src_train
    assert "get_cosine_schedule_with_warmup" not in src_train

    src_bench = inspect.getsource(bgpu)
    assert "logits[:, -1, yes_id] - out.logits[:, -1, no_id]" in src_bench
    assert "truncate_head_tail" in src_bench
    assert "baseline_text" in src_bench

    proto = json.loads((QLORA_DIR / "strict_qlora_protocol.json").read_text(encoding="utf-8"))
    assert proto["model_class"] == "AutoModelForCausalLM"
    assert proto["peft_task_type"] == "CAUSAL_LM"
    assert proto["optimization"]["effective_batch_size"] == 8
    assert proto["hyperparameter_grid"]["N64"]["epochs"] == [3, 5]
    assert proto["hyperparameter_grid"]["N256"]["epochs"] == [2, 3, 4]
    assert proto["hyperparameter_grid"]["N513"]["shared_cv_across_seeds"] is True


def test_evidence_and_baseline_text_formatters():
    """Verify display_evidence and baseline_text produce exact expected prompt blocks."""
    sample = {
        "body": "Earthquake strikes coastal town.",
        "published_utc": "2026-01-01T00:00:00Z",
        "is_reply": False,
        "is_quote": True,
        "has_media": False,
    }
    ev = tq.display_evidence(sample)
    assert "BODY:\nEarthquake strikes coastal town." in ev
    assert "timestamp=2026-01-01T00:00:00Z; reply=False; quote=True; media=False" in ev
    bt = bgpu.baseline_text(sample)
    assert bt == "Earthquake strikes coastal town.\nis_reply_False is_quote_True has_media_False"


def test_qlora_strict_supervision_budgets_and_cv_grids():
    """Full Level-A verification of nested subsets, exact CV grids, tie-breaker, N=513 sharing, and HP parity."""
    assert rqs.verify_strict_supervision_budgets() == 12


def test_qlora_and_direct_threshold_replay_and_binary_decision_parity():
    """DEV Cal CP/Nominal replay matches stored binary prediction arrays (0 flips) and all per-seed/summary metrics."""
    cohorts = rqs.load_all_cohort_records()
    n_q, n_d, n_dec = rqs.verify_qlora_and_direct_replay(cohorts)
    assert n_q == 96
    assert n_d == 96
    assert n_dec == 2 * 12 * 2 * 1253


def test_qlora_independent_holm_48():
    """Dedicated 48-row QLoRA Holm ledger matches unrounded empirical and plus-one recomputation."""
    cohorts = rqs.load_all_cohort_records()
    assert rqs.verify_holm_and_optional_bootstrap(cohorts, full_bootstrap=False) == 48


def test_unified_gpu_timings_ratios_and_1253_parity_from_raw_npz():
    """Recompute all unified GPU means, quantiles, speedup ratios, batching arithmetic, and 1,253-item parity from raw NPZs."""
    gpu = rqs.verify_unified_gpu_and_parity()
    assert gpu["rob_bs1_ms"] == 7.68
    assert gpu["deb_bs1_ms"] == 14.21
    assert gpu["lp_bs1_ms"] == 168.25
    assert gpu["qlora_bs1_ms"] == 207.98
    assert gpu["rob_vs_lp_bs1"] == 21.9
    assert gpu["deb_vs_lp_bs1"] == 11.8
    assert gpu["rob_vs_qlora_bs1"] == 27.1
    assert gpu["deb_vs_qlora_bs1"] == 14.6
    assert gpu["lp_vs_qlora_bs1"] == 1.24
    assert gpu["lp_vs_qlora_red_pct"] == 19.1
    assert gpu["peak_rob_vs_lp"] == 108.6
    assert gpu["peak_deb_vs_lp"] == 33.0
    assert gpu["peak_rob_vs_qlora"] == 146.0
    assert gpu["peak_deb_vs_qlora"] == 44.4
    assert gpu["parity_max_abs_diff"] <= 1e-7
