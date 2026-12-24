"""Tests verifying programmatic reproduction of ConfCascade ablations, OOD guard analysis,
and long-input (EA-CORE-1100) common-subset sensitivity directly from public predictions."""
from __future__ import annotations

import csv
from pathlib import Path

from scripts.reproduce_cascade_ablations import (
    recompute_cascade_ablations,
    recompute_long_input_sensitivity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cascade_ablations_reproduce_published_csvs_and_7518_binary_parity():
    macro_rows, ood_rows, audit = recompute_cascade_ablations(REPO_ROOT)

    assert audit["max_score_reconstruction_diff"] < 1e-12
    assert audit["total_decisions_compared"] == 7518
    assert audit["total_binary_diffs_full_vs_ccp"] == 0
    assert audit["total_binary_diffs_noood_vs_ccp"] == 0

    # Verify against published results/cascade_ablation.csv
    pub_ab = list(csv.DictReader((REPO_ROOT / "results/cascade_ablation.csv").open(encoding="utf-8")))
    pub_map = {(r["dataset"], r["method"]): r for r in pub_ab}
    for r in macro_rows:
        ref = pub_map[(r["dataset"], r["method"])]
        for col in ("Retention", "FPR", "Precision", "F1", "AUROC", "PR_AUC", "pAUC_std"):
            assert abs(float(r[col]) - float(ref[col])) <= 1e-6

    # Verify against published results/ood_guard_analysis.csv
    pub_ood = list(csv.DictReader((REPO_ROOT / "results/ood_guard_analysis.csv").open(encoding="utf-8")))
    assert len(ood_rows) == len(pub_ood) == 4
    total_add_esc = sum(r["additional_escalations_by_ood"] for r in ood_rows)
    total_pos_rescued = sum(r["positives_rescued_6bb_sum"] for r in ood_rows)
    assert total_add_esc == 7
    assert total_pos_rescued == 0
    for r, ref in zip(ood_rows, pub_ood):
        assert r["dataset"] == ref["dataset"]
        assert r["ood_flagged_count"] == int(ref["ood_flagged_count"])
        assert r["orig_early_reject_count"] == int(ref["orig_early_reject_count"])
        assert r["without_ood_early_reject_count"] == int(ref["without_ood_early_reject_count"])


def test_long_input_sensitivity_reproduces_common_subset_563():
    rows = recompute_long_input_sensitivity(REPO_ROOT)
    pub = list(csv.DictReader((REPO_ROOT / "results/long_input_sensitivity.csv").open(encoding="utf-8")))
    assert len(rows) == len(pub) == 10
    for r, ref in zip(rows, pub):
        assert r["subset"] == ref["subset"] and r["method"] == ref["method"]
        for col in ("Retention", "FPR", "F1", "AUROC", "PR_AUC"):
            assert abs(float(r[col]) - float(ref[col])) <= 1e-6
    lp_563 = next(r for r in rows if r["subset"] == "Common_Subset_563" and r["method"] == "LayerProbe (Nom)")
    dir_563 = next(r for r in rows if r["subset"] == "Common_Subset_563" and r["method"] == "Direct")
    assert round(lp_563["AUROC"], 4) == 0.9498
    assert round(dir_563["AUROC"], 4) == 0.8846
