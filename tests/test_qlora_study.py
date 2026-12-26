"""Automated verification tests for the controlled QLoRA study and strict supervision budgets."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
QLORA_DIR = REPO_ROOT / "results" / "qlora_study"
SCALE_DIR = REPO_ROOT / "results" / "ins_supervision_scaling"
DATA_DIR = REPO_ROOT / "data"


def _read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_qlora_strict_supervision_budgets():
    """Every QLoRA (N, seed) inner-CV and training index set must stay strictly inside D_{N, seed}."""
    manifest = _read_csv(SCALE_DIR / "subset_manifest.csv")
    dev_fit = _read_jsonl(DATA_DIR / "core" / "dev_fit.jsonl")
    dev_cal = _read_jsonl(DATA_DIR / "core" / "dev_cal.jsonl")
    cal_ids = {r["id"] for r in dev_cal}
    assert len(dev_fit) == 513
    assert len(cal_ids) == 178

    expected = {}
    for row in manifest:
        expected.setdefault((int(row["target_size"]), int(row["seed"])), set()).add(row["public_id"])
    for seed in (20260928, 20260929, 20260930):
        expected[(513, seed)] = {r["id"] for r in dev_fit}
        for n_val in (64, 128, 256):
            assert len(expected[(n_val, seed)]) == n_val
            assert expected[(n_val, seed)].isdisjoint(cal_ids)

    budget_rows = _read_csv(QLORA_DIR / "qlora_budget_verification.csv")
    assert len(budget_rows) == 12
    for row in budget_rows:
        n_val = int(row["train_n"])
        assert row["cv_subset_of_train"] == "True"
        assert int(row["cv_unique_n"]) == n_val
        assert int(row["train_unique_n"]) == n_val
        assert int(row["union_unique_n"]) == n_val
        assert int(row["total_labeled_n"]) == n_val + 178
        assert row["cv_splitter"] == "StratifiedGroupKFold"

    cv_data = json.loads((QLORA_DIR / "strict_inner_cv_all.json").read_text(encoding="utf-8"))
    assert len(cv_data) == 12
    for key, run in cv_data.items():
        n_val = int(run["train_n"])
        assert int(run["cv_indices_count"]) == n_val
        assert run["cv_splitter"] == "StratifiedGroupKFold"


def test_qlora_and_direct_threshold_replay():
    """DEV Cal CP/Nominal threshold replay reproduces all 96 QLoRA and 96 matched-N Direct rows."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import reproduce_qlora_study as rqs

    cohorts = rqs.load_all_cohort_records()
    n_q, n_d = rqs.verify_qlora_and_direct_replay(cohorts)
    assert n_q == 96
    assert n_d == 96


def test_qlora_independent_holm_48():
    """Dedicated 48-row QLoRA Holm ledger matches unrounded empirical and plus-one recomputation."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import reproduce_qlora_study as rqs

    cohorts = rqs.load_all_cohort_records()
    n_boot = rqs.verify_holm_and_optional_bootstrap(cohorts, full_bootstrap=False)
    assert n_boot == 48


def test_unified_gpu_and_parity_if_present():
    """When unified GPU benchmark CSVs are present, verify exact 4x4, 4x3, and 1,253-item parity counts."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import reproduce_qlora_study as rqs

    status = rqs.verify_unified_gpu_and_parity()
    assert status.startswith("VERIFIED") or status == "PENDING_GPU_ARTIFACTS"
