"""Tests for complete-stream score availability, loss decomposition, and JSON safety."""
import json
from pathlib import Path
import numpy as np

from src.evaluation.metrics import compute_complete_stream_metrics, sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_binary_only_never_infers_full_coverage():
    y = np.array([1, 1, 0, 0], dtype=np.int8)
    pred = np.array([1, 0, 0, 1], dtype=np.int8)
    m = compute_complete_stream_metrics(y, pred, scores=None)
    assert m["overall_score_coverage"] is None
    assert m["upstream_pos_loss_count"] is None
    assert m["AUROC"] is None
    json.dumps(sanitize_for_json(m), allow_nan=False)


def test_qwen_extraction_eval_loss_decomposition():
    npz = np.load(REPO_ROOT / "results/predictions/core_eval_temporal_predictions.npz", allow_pickle=False)
    y = npz["eval__y"]
    sc = npz["eval__Qwen2_5_7B__Extraction__score"]
    pr = npz["eval__Qwen2_5_7B__Extraction__pred"]
    m = compute_complete_stream_metrics(y, pr, scores=sc, policy_type="fail_closed")
    assert m["n"] == 564
    assert m["n_scored"] == 478
    assert m["n_pos_scored"] == 167
    assert m["upstream_pos_loss_count"] == 18
    assert m["decision_pos_loss_count"] == 11
    assert m["total_missed_positives"] == 29
    assert m["loss_identity_verified"] is True
    assert round(m["overall_score_coverage"], 4) == 0.8475
    assert round(m["positive_score_coverage"], 4) == 0.9027
    assert round(m["upstream_pos_loss_rate"], 4) == 0.0973
    json.dumps(sanitize_for_json(m), allow_nan=False)
