"""Automated tests for fine-tuned supervised encoder artifacts and evaluation logic."""
from __future__ import annotations

import hashlib
import json
import pathlib
import numpy as np

from scripts.evaluate_supervised_encoder import verify_against_csvs
from scripts.train_supervised_encoder import (
    canonical_text_sha256,
    format_encoder_input,
    load_verified_jsonl,
    select_cal_threshold,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_supervised_encoder_cpu_replay_matches_csvs() -> None:
    res = verify_against_csvs(
        REPO_ROOT / "results" / "predictions" / "supervised_encoder_predictions.npz",
        REPO_ROOT / "results" / "supervised_encoder_results.csv",
        REPO_ROOT / "results" / "supervised_encoder_per_seed.csv",
        tol=1e-5,
    )
    assert res["summary_rows"] == 16
    assert res["per_seed_rows"] == 48
    assert res["summary_max_abs_diff"] < 1e-5
    assert res["per_seed_max_abs_diff"] < 1e-5


def test_supervised_encoder_config_and_not_run_disclosure() -> None:
    cfg = json.loads((REPO_ROOT / "configs" / "supervised_encoder_config.json").read_text(encoding="utf-8"))
    assert cfg["DeBERTa-v3-base-FT"]["precision"] == "float32"
    assert cfg["DeBERTa-v3-base-FT"]["pinned_revision"] == "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
    assert cfg["RoBERTa-base-FT"]["precision"] == "bfloat16"
    assert cfg["RoBERTa-base-FT"]["pinned_revision"] == "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
    assert cfg["BGE-M3-FT"]["status"] == "NOT RUN"


def test_predictions_sha256sums_all_valid() -> None:
    pred_dir = REPO_ROOT / "results" / "predictions"
    lines = [l.strip() for l in (pred_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 3
    for line in lines:
        expected, fname = line.split()
        actual = hashlib.sha256((pred_dir / fname).read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {fname}"


def test_encoder_helpers() -> None:
    s = format_encoder_input("  Hello world  ", is_reply=True, is_quote=False, has_media=True)
    assert s == "Hello world\nis_reply=1 is_quote=0 has_media=1"
    assert canonical_text_sha256("  Hello   WORLD ") == canonical_text_sha256("hello world")
    y = np.array([0, 0, 0, 0, 1, 1], dtype=int)
    scores = np.array([-2.0, -1.0, 0.0, 1.0, 0.5, 2.0], dtype=float)
    out = select_cal_threshold(y, scores, k_max=1)
    assert out["cal_FP"] <= 1
    assert out["cal_TP"] == 2


def test_load_verified_jsonl_rejects_hash_tampering(tmp_path: pathlib.Path) -> None:
    import pytest

    manifest = tmp_path / "manifest.jsonl"
    local = tmp_path / "local.jsonl"
    sha = canonical_text_sha256("Earthquake hits coast")
    manifest.write_text(
        json.dumps({"id": "EA-1", "text_sha256": sha, "is_reply": False, "is_quote": False, "has_media": False}) + "\n",
        encoding="utf-8",
    )
    local.write_text(
        json.dumps({"id": "EA-1", "text": "Earthquake hits coast", "is_reply": False, "is_quote": False, "has_media": False}) + "\n",
        encoding="utf-8",
    )
    rows = load_verified_jsonl(local, manifest, research_mode=False)
    assert len(rows) == 1

    # Tamper text -> must fail
    local.write_text(
        json.dumps({"id": "EA-1", "text": "Tampered text", "is_reply": False, "is_quote": False, "has_media": False}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256"):
        load_verified_jsonl(local, manifest, research_mode=False)
