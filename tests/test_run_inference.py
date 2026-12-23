"""Regression tests for scripts/run_inference.py, configs/models.json, Extraction error semantics,
and direct source-of-truth result CSV integrity.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.benchmark_latency import canonical_text_sha256
from scripts.run_inference import (
    load_verified_jsonl,
    resolve_bge_protocol,
    run_extraction_logic,
    verify_model_config_sha256,
)
from src.baselines.prompts import build_baseline_text

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@pytest.fixture()
def mini_split_fixture(tmp_path: Path):
    pub_dir = tmp_path / "pub_data"
    loc_dir = tmp_path / "loc_data"
    pub_rows, loc_rows = [], []
    for i, pid in enumerate(["EA-CORE-0692", "EA-CORE-0693"]):
        txt = f"Concrete incident report number {i} for test item {pid}."
        sha = canonical_text_sha256(txt)
        meta = {
            "id": pid,
            "split": "eval",
            "published_utc": f"2026-10-04T00:0{i}:00Z",
            "is_reply": bool(i == 1),
            "is_quote": False,
            "has_media": bool(i == 0),
            "text_sha256": sha,
        }
        pub_rows.append({**meta, "admission_label": i, "text": None})
        loc_rows.append({**meta, "text": txt, "text_verified": True})
    _write_jsonl(pub_dir / "core/eval.jsonl", pub_rows)
    _write_jsonl(pub_dir / "core/temporal.jsonl", [
        {
            "id": "EA-CORE-1256",
            "split": "temporal",
            "published_utc": "2026-10-06T00:00:00Z",
            "is_reply": False,
            "is_quote": False,
            "has_media": False,
            "text_sha256": canonical_text_sha256("Temporal post text."),
            "admission_label": 0,
            "text": None,
        }
    ])
    loc_eval = loc_dir / "core/eval.jsonl"
    _write_jsonl(loc_eval, loc_rows)
    return pub_dir, loc_eval, loc_rows


def test_run_inference_strict_manifest_rejects_all_tampering_modes(mini_split_fixture):
    pub_dir, loc_eval, orig_rows = mini_split_fixture

    # Happy path passes strict formal verification
    rows, ok = load_verified_jsonl(loc_eval, split="eval", public_data_dir=pub_dir, research_mode=False)
    assert len(rows) == 2 and ok is True

    # 1. Wrong hash even when text_verified=True
    r1 = [dict(x) for x in orig_rows]
    r1[0]["text_sha256"] = "0" * 64
    r1[0]["text_verified"] = True
    _write_jsonl(loc_eval, r1)
    with pytest.raises(ValueError, match="disagrees with public manifest"):
        load_verified_jsonl(loc_eval, split="eval", public_data_dir=pub_dir)

    # 2. Modified text with original hash and text_verified=True
    r2 = [dict(x) for x in orig_rows]
    r2[0]["text"] = "Modified post body text!"
    r2[0]["text_verified"] = True
    _write_jsonl(loc_eval, r2)
    with pytest.raises(ValueError, match="canonical text_sha256 mismatch"):
        load_verified_jsonl(loc_eval, split="eval", public_data_dir=pub_dir)

    # 3. Missing text_sha256 field AND tampered text
    r3 = [dict(x) for x in orig_rows]
    r3[0].pop("text_sha256")
    r3[0]["text"] = "Tampered text without hash field."
    _write_jsonl(loc_eval, r3)
    with pytest.raises(ValueError, match="canonical text_sha256 mismatch"):
        load_verified_jsonl(loc_eval, split="eval", public_data_dir=pub_dir)

    # 4. Forged self-consistent local hash matching tampered text
    r4 = [dict(x) for x in orig_rows]
    r4[0]["text"] = "Forged text with matching forged local sha256."
    r4[0]["text_sha256"] = canonical_text_sha256(r4[0]["text"])
    r4[0]["text_verified"] = True
    _write_jsonl(loc_eval, r4)
    with pytest.raises(ValueError, match="canonical text_sha256 mismatch"):
        load_verified_jsonl(loc_eval, split="eval", public_data_dir=pub_dir)

    # 5. Duplicate ID
    r5 = [dict(orig_rows[0]), dict(orig_rows[0])]
    _write_jsonl(loc_eval, r5)
    with pytest.raises(ValueError, match="Duplicate public ID"):
        load_verified_jsonl(loc_eval, split="eval", public_data_dir=pub_dir)

    # 6. Wrong split (passing eval JSONL as temporal)
    _write_jsonl(loc_eval, orig_rows)
    with pytest.raises(ValueError, match="Public ID set mismatch"):
        load_verified_jsonl(loc_eval, split="temporal", public_data_dir=pub_dir)

    # 7. Modified structural metadata (is_reply / published_utc)
    r7 = [dict(x) for x in orig_rows]
    r7[0]["is_reply"] = not r7[0]["is_reply"]
    _write_jsonl(loc_eval, r7)
    with pytest.raises(ValueError, match="is_reply mismatch"):
        load_verified_jsonl(loc_eval, split="eval", public_data_dir=pub_dir)

    r7b = [dict(x) for x in orig_rows]
    r7b[0]["published_utc"] = "1999-01-01T00:00:00Z"
    _write_jsonl(loc_eval, r7b)
    with pytest.raises(ValueError, match="published_utc mismatch"):
        load_verified_jsonl(loc_eval, split="eval", public_data_dir=pub_dir)

    # 8. --allow-unverified forbidden outside --research-mode; explicit --research-mode succeeds
    with pytest.raises(ValueError, match="requires explicit --research-mode"):
        load_verified_jsonl(loc_eval, split="eval", public_data_dir=pub_dir, research_mode=False, allow_unverified=True)
    res_rows, res_ok = load_verified_jsonl(loc_eval, split="eval", public_data_dir=pub_dir, research_mode=True, allow_unverified=True)
    assert len(res_rows) == 2 and res_ok is True


def test_models_json_text_format_revision_and_config_sha(tmp_path: Path):
    models_cfg = json.loads((REPO_ROOT / "configs/models.json").read_text(encoding="utf-8"))
    fmt = models_cfg["encoder"]["text_format"]
    sample = {"text": "Earthquake struck coast.", "is_reply": False, "is_quote": True, "has_media": False}
    formatted = fmt.format(
        body=sample["text"],
        is_reply=sample["is_reply"],
        is_quote=sample["is_quote"],
        has_media=sample["has_media"],
    )
    assert formatted == build_baseline_text(sample)
    assert "\\n" not in formatted and "\n" in formatted

    # Pinned BGE-M3 revision verified; 6 LLM hub revisions remain null (not fabricated)
    assert models_cfg["encoder"]["revision"] == "5617a9f61b028005a4858fdac845db406aefb181"
    for bb, cfg in models_cfg["backbones"].items():
        assert cfg["hub_revision"] is None
        assert len(cfg["config_sha256"]) == 64

    # Historical BGE protocol resolution
    assert resolve_bge_protocol("auto", "eval") == ("cpu", "fp32", 8)
    assert resolve_bge_protocol("auto", "temporal") == ("cpu", "fp32", 8)
    assert resolve_bge_protocol("auto", "crisislext26") == ("cuda", "bf16", 1)
    assert resolve_bge_protocol("auto", "rumoureval_reddit") == ("cuda", "bf16", 1)

    # Local config.json SHA-256 verification
    fake_model_dir = tmp_path / "fake_llm"
    fake_model_dir.mkdir()
    cfg_bytes = b'{"model_type": "qwen2", "hidden_size": 3584}\n'
    (fake_model_dir / "config.json").write_bytes(cfg_bytes)
    good_sha = hashlib.sha256(cfg_bytes).hexdigest()
    res_ok = verify_model_config_sha256(str(fake_model_dir), good_sha, "Qwen2.5-7B", strict=True)
    assert res_ok["verified"] is True
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_model_config_sha256(str(fake_model_dir), "f" * 64, "Qwen2.5-7B", strict=True)


def test_extraction_error_semantics_match_infer_item():
    prompts_cfg = json.loads((REPO_ROOT / "configs/prompts.json").read_text(encoding="utf-8"))
    rec = {
        "id": "EA-TEST",
        "text": "A major earthquake struck the coastal region on Friday.",
        "published_utc": "2026-10-04T00:00:00Z",
        "is_reply": False,
        "is_quote": False,
        "has_media": False,
    }

    # VALID_SCORE
    sc, st, sub = run_extraction_logic(
        rec,
        gen_fn=lambda _: '["major earthquake struck"]',
        score_validity_fn=lambda _: 2.75,
        prompts_cfg=prompts_cfg,
    )
    assert st == "VALID_SCORE" and sub == "NONE" and np.isclose(sc, 2.75)

    # VALID_EMPTY
    sc, st, sub = run_extraction_logic(rec, gen_fn=lambda _: "[]", score_validity_fn=lambda _: 0.0, prompts_cfg=prompts_cfg)
    assert st == "VALID_EMPTY" and sub == "VALID_EMPTY" and np.isnan(sc)

    # NON_FINITE_LOGIT
    sc, st, sub = run_extraction_logic(
        rec,
        gen_fn=lambda _: '["major earthquake struck"]',
        score_validity_fn=lambda _: float("nan"),
        prompts_cfg=prompts_cfg,
    )
    assert st == "TECH_FAILURE" and sub == "NON_FINITE_LOGIT" and np.isnan(sc)

    # MODEL_ERROR on >4096 candidate validity call (raises ValueError inside encode_strict)
    def raise_overlong(_):
        raise ValueError("Input exceeds 4096 tokens: 4200")

    sc, st, sub = run_extraction_logic(
        rec,
        gen_fn=lambda _: '["major earthquake struck"]',
        score_validity_fn=raise_overlong,
        prompts_cfg=prompts_cfg,
    )
    assert st == "TECH_FAILURE" and sub == "MODEL_ERROR" and np.isnan(sc)

    # MODEL_ERROR on generation failure
    sc, st, sub = run_extraction_logic(rec, gen_fn=raise_overlong, score_validity_fn=lambda _: 1.0, prompts_cfg=prompts_cfg)
    assert st == "TECH_FAILURE" and sub == "MODEL_ERROR" and np.isnan(sc)


def test_direct_source_result_csvs_integrity():
    # 336-row per_backbone_results.csv (84 per dataset x 4)
    pb = list(csv.DictReader((REPO_ROOT / "results/per_backbone_results.csv").open(encoding="utf-8")))
    assert len(pb) == 336
    for ds in ("Eval", "Temporal", "CrisisLexT26", "RumourEval2019_Reddit"):
        assert sum(1 for r in pb if r["dataset"] == ds) == 84
    # Extract-Fallback has no continuous score -> AUROC & PR_AUC empty
    ef = [r for r in pb if r["method"] == "Extract-Fallback"]
    assert len(ef) == 24 and all(r["AUROC"] == "" and r["PR_AUC"] == "" for r in ef)

    # robustness.csv: strictly numeric columns (no LP_AUROC=... strings in F1)
    rob = list(csv.DictReader((REPO_ROOT / "results/robustness.csv").open(encoding="utf-8")))
    assert len(rob) == 144
    for r in rob:
        for col in ("Retention", "FPR", "F1", "AUROC", "reference_layerprobe_AUROC"):
            if r[col] != "":
                float(r[col])

    # downstream_retrieval.csv uses crisis_Candidate_Reduction (not crisis_Index_Reduction)
    with (REPO_ROOT / "results/downstream_retrieval.csv").open(encoding="utf-8") as f:
        hdr = next(csv.reader(f))
    assert "crisis_Candidate_Reduction" in hdr and "crisis_Index_Reduction" not in hdr

    # failure_states.csv: exact 72 rows
    fs = list(csv.DictReader((REPO_ROOT / "results/failure_states.csv").open(encoding="utf-8")))
    assert len(fs) == 72
