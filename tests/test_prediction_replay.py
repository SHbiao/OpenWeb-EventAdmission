"""Tests for Level A frozen prediction replay across all 4 test sets (78 rows)."""
from pathlib import Path
import numpy as np

from scripts.reproduce import eval_core_split, eval_external_split

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_full_78_row_replay_and_extraction_ranking():
    core = np.load(REPO_ROOT / "results/predictions/core_eval_temporal_predictions.npz", allow_pickle=False)
    ext = np.load(REPO_ROOT / "results/predictions/external_360_predictions.npz", allow_pickle=False)

    ev = eval_core_split(core, "eval")
    tp = eval_core_split(core, "temporal")
    cl = eval_external_split(ext, "CrisisLexT26")
    rd = eval_external_split(ext, "RumourEval2019_Reddit")

    assert len(ev) == 19 and len(tp) == 19 and len(cl) == 20 and len(rd) == 20

    ev_ext = next(r for r in ev if r["method"] == "Extraction")
    assert round(ev_ext["AUROC"], 4) == 0.8530
    assert round(ev_ext["PR_AUC"], 4) == 0.7631
    assert round(ev_ext["pAUC_std"], 4) == 0.7820

    tp_ext = next(r for r in tp if r["method"] == "Extraction")
    assert round(tp_ext["AUROC"], 4) == 0.8230
    assert round(tp_ext["PR_AUC"], 4) == 0.4771
    assert round(tp_ext["pAUC_std"], 4) == 0.7840

    ev_ccp = next(r for r in ev if r["method"] == "ConfCascade-Probe" and r["calibration"] == "CP")
    assert round(ev_ccp["F1"], 4) == 0.8238
    assert round(ev_ccp["AUROC"], 4) == 0.9539
    assert ev_ccp["fpr_le_20_count"] == "6/6"
