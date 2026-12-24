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
from scripts.fit import (
    validate_bge_embeddings,
    validate_cache_provenance,
    validate_hidden_states_cache,
)
from scripts.run_inference import (
    extract_bge_embeddings,
    load_verified_jsonl,
    resolve_bge_protocol,
    resolve_bge_protocol_spec,
    run_extraction_logic,
    run_llm_backbone_loop,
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


# ---------------------------------------------------------------------------
# Regression tests for LayerProbe hidden-state integrity, BGE actual runtime
# protocol guards, fit.py provenance/integrity validation, and paired naming.
# ---------------------------------------------------------------------------

class _DummyOut:
    def __init__(self, logits=None, hidden_states=None):
        self.logits = logits
        self.hidden_states = hidden_states


def _sample_records(n: int = 2):
    return [
        {
            "id": f"EA-MOCK-{i:04d}",
            "text": f"Official report of earthquake event number {i} in coastal region.",
            "published_utc": f"2026-10-04T00:0{i}:00Z",
            "is_reply": False,
            "is_quote": False,
            "has_media": False,
        }
        for i in range(n)
    ]


def _make_valid_hidden_states(n_layers: int, h_dim: int, val: float = 0.5):
    return tuple(np.full((1, 4, h_dim), val + 0.1 * li, dtype=np.float32) for li in range(n_layers))


def _make_logits(yes_id: int = 1, no_id: int = 0, yes_v: float = 2.0, no_v: float = -0.5):
    arr = np.zeros((1, 4, 8), dtype=np.float32)
    arr[0, -1, yes_id] = yes_v
    arr[0, -1, no_id] = no_v
    return arr


def test_hidden_state_normal_forward_all_and_layerprobe():
    prompts_cfg = json.loads((REPO_ROOT / "configs/prompts.json").read_text(encoding="utf-8"))
    recs = _sample_records(2)
    layers = [1, 3]
    h_dim = 6

    out_all = run_llm_backbone_loop(
        records=recs,
        backbone_name="Qwen2.5-7B",
        layers=layers,
        h_dim=h_dim,
        np_dtype=np.float16,
        th_dtype=np.float16,
        max_input_tokens=4096,
        mode="all",
        prompts_cfg=prompts_cfg,
        format_chat_fn=lambda s, u: f"{s}\n{u}",
        tokenize_fn=lambda _: {"input_ids": np.ones((1, 10), dtype=np.int64)},
        forward_fn=lambda enc, need_hs: _DummyOut(
            logits=_make_logits(1, 0, 3.0, 1.0),
            hidden_states=_make_valid_hidden_states(5, h_dim) if need_hs else None,
        ),
        yes_id=1,
        no_id=0,
        gen_fn=lambda _: "[]",
        score_validity_fn=lambda _: 0.0,
    )
    assert out_all["hidden_states"].shape == (2, 2, h_dim)
    assert bool(np.all(out_all["hidden_states_valid"]))
    assert bool(np.all(np.isfinite(out_all["hidden_states"])))
    assert np.allclose(out_all["direct_logits"], [2.0, 2.0])
    assert out_all["ext_states"] == ["VALID_EMPTY", "VALID_EMPTY"]


def test_hidden_state_rejects_forward_runtime_exception():
    prompts_cfg = json.loads((REPO_ROOT / "configs/prompts.json").read_text(encoding="utf-8"))
    recs = _sample_records(2)

    def _boom(enc, need_hs):
        raise RuntimeError("Simulated CUDA OOM during forward")

    for mode in ("all", "layerprobe"):
        with pytest.raises(RuntimeError, match="forward failed"):
            run_llm_backbone_loop(
                records=recs,
                backbone_name="Qwen2.5-7B",
                layers=[1, 3],
                h_dim=6,
                np_dtype=np.float16,
                th_dtype=np.float16,
                max_input_tokens=4096,
                mode=mode,
                prompts_cfg=prompts_cfg,
                format_chat_fn=lambda s, u: u,
                tokenize_fn=lambda _: {"input_ids": np.ones((1, 10), dtype=np.int64)},
                forward_fn=_boom,
                yes_id=1,
                no_id=0,
                gen_fn=lambda _: "[]",
                score_validity_fn=lambda _: 0.0,
            )


def test_hidden_state_rejects_partial_missing_layer():
    prompts_cfg = json.loads((REPO_ROOT / "configs/prompts.json").read_text(encoding="utf-8"))
    recs = _sample_records(1)

    # Layer 3 is None while layer 1 is valid
    partial_hs = [np.full((1, 4, 6), 0.3, dtype=np.float32) for _ in range(4)]
    partial_hs[3] = None

    with pytest.raises(RuntimeError, match="missing requested hidden_state layer=3"):
        run_llm_backbone_loop(
            records=recs,
            backbone_name="Qwen2.5-7B",
            layers=[1, 3],
            h_dim=6,
            np_dtype=np.float16,
            th_dtype=np.float16,
            max_input_tokens=4096,
            mode="layerprobe",
            prompts_cfg=prompts_cfg,
            format_chat_fn=lambda s, u: u,
            tokenize_fn=lambda _: {"input_ids": np.ones((1, 10), dtype=np.int64)},
            forward_fn=lambda enc, need_hs: _DummyOut(logits=_make_logits(), hidden_states=tuple(partial_hs)),
            yes_id=1,
            no_id=0,
        )

    # Tuple too short for requested layer 4
    short_hs = _make_valid_hidden_states(3, 6)
    with pytest.raises(RuntimeError, match="missing requested hidden_state layer=4"):
        run_llm_backbone_loop(
            records=recs,
            backbone_name="Qwen2.5-7B",
            layers=[1, 4],
            h_dim=6,
            np_dtype=np.float16,
            th_dtype=np.float16,
            max_input_tokens=4096,
            mode="layerprobe",
            prompts_cfg=prompts_cfg,
            format_chat_fn=lambda s, u: u,
            tokenize_fn=lambda _: {"input_ids": np.ones((1, 10), dtype=np.int64)},
            forward_fn=lambda enc, need_hs: _DummyOut(logits=_make_logits(), hidden_states=short_hs),
            yes_id=1,
            no_id=0,
        )


@pytest.mark.parametrize("bad_val,err_pat", [(np.nan, "non-finite"), (np.inf, "non-finite"), (0.0, "all-zero")])
def test_hidden_state_rejects_nan_inf_and_all_zero(bad_val, err_pat):
    prompts_cfg = json.loads((REPO_ROOT / "configs/prompts.json").read_text(encoding="utf-8"))
    recs = _sample_records(1)
    hs_list = list(_make_valid_hidden_states(4, 6, val=0.4))
    hs_list[2] = np.full((1, 4, 6), bad_val, dtype=np.float32)

    with pytest.raises(ValueError, match=err_pat):
        run_llm_backbone_loop(
            records=recs,
            backbone_name="Gemma3-12B",
            layers=[1, 2],
            h_dim=6,
            np_dtype=np.float32,
            th_dtype=np.float32,
            max_input_tokens=4096,
            mode="all",
            prompts_cfg=prompts_cfg,
            format_chat_fn=lambda s, u: u,
            tokenize_fn=lambda _: {"input_ids": np.ones((1, 10), dtype=np.int64)},
            forward_fn=lambda enc, need_hs: _DummyOut(logits=_make_logits(), hidden_states=tuple(hs_list)),
            yes_id=1,
            no_id=0,
            gen_fn=lambda _: "[]",
            score_validity_fn=lambda _: 0.0,
        )


def test_hidden_state_truncated_branch_success_and_error():
    prompts_cfg = json.loads((REPO_ROOT / "configs/prompts.json").read_text(encoding="utf-8"))
    recs = _sample_records(1)
    overlong_tok = lambda _: {"input_ids": np.ones((1, 4200), dtype=np.int64)}

    # Valid truncated hidden state: Direct remains NaN (missing-score), LayerProbe succeeds
    ok_res = run_llm_backbone_loop(
        records=recs,
        backbone_name="Qwen2.5-7B",
        layers=[1, 2],
        h_dim=6,
        np_dtype=np.float16,
        th_dtype=np.float16,
        max_input_tokens=4096,
        mode="all",
        prompts_cfg=prompts_cfg,
        format_chat_fn=lambda s, u: u,
        tokenize_fn=overlong_tok,
        forward_fn=lambda enc, need_hs: _DummyOut(hidden_states=_make_valid_hidden_states(4, 6)),
        yes_id=1,
        no_id=0,
        gen_fn=lambda _: "[]",
        score_validity_fn=lambda _: 0.0,
    )
    assert np.isnan(ok_res["direct_logits"][0])
    assert bool(np.all(ok_res["hidden_states_valid"]))

    # Runtime exception on truncated branch must raise immediately
    def _trunc_boom(enc, need_hs):
        raise RuntimeError("Truncated branch forward error")

    with pytest.raises(RuntimeError, match="truncated forward failed"):
        run_llm_backbone_loop(
            records=recs,
            backbone_name="Qwen2.5-7B",
            layers=[1, 2],
            h_dim=6,
            np_dtype=np.float16,
            th_dtype=np.float16,
            max_input_tokens=4096,
            mode="layerprobe",
            prompts_cfg=prompts_cfg,
            format_chat_fn=lambda s, u: u,
            tokenize_fn=overlong_tok,
            forward_fn=_trunc_boom,
            yes_id=1,
            no_id=0,
        )

    # All-zero hidden state on truncated branch must raise
    zero_hs = tuple(np.zeros((1, 4, 6), dtype=np.float32) for _ in range(4))
    with pytest.raises(ValueError, match="all-zero"):
        run_llm_backbone_loop(
            records=recs,
            backbone_name="Qwen2.5-7B",
            layers=[1, 2],
            h_dim=6,
            np_dtype=np.float16,
            th_dtype=np.float16,
            max_input_tokens=4096,
            mode="all",
            prompts_cfg=prompts_cfg,
            format_chat_fn=lambda s, u: u,
            tokenize_fn=overlong_tok,
            forward_fn=lambda enc, need_hs: _DummyOut(hidden_states=zero_hs),
            yes_id=1,
            no_id=0,
            gen_fn=lambda _: "[]",
            score_validity_fn=lambda _: 0.0,
        )


def test_direct_only_preserves_missing_score_semantics():
    prompts_cfg = json.loads((REPO_ROOT / "configs/prompts.json").read_text(encoding="utf-8"))
    recs = _sample_records(2)
    call_idx = {"n": 0}

    def _fail_first(enc, need_hs):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            raise RuntimeError("Direct standalone transient failure")
        return _DummyOut(logits=_make_logits(1, 0, 1.5, -0.5))

    res = run_llm_backbone_loop(
        records=recs,
        backbone_name="Qwen2.5-7B",
        layers=[1],
        h_dim=6,
        np_dtype=np.float16,
        th_dtype=np.float16,
        max_input_tokens=4096,
        mode="direct",
        prompts_cfg=prompts_cfg,
        format_chat_fn=lambda s, u: u,
        tokenize_fn=lambda _: {"input_ids": np.ones((1, 10), dtype=np.int64)},
        forward_fn=_fail_first,
        yes_id=1,
        no_id=0,
    )
    assert res["hidden_states"] is None
    assert np.isnan(res["direct_logits"][0])
    assert np.isclose(res["direct_logits"][1], 2.0)


def test_bge_protocol_strict_cuda_enforcement_and_actual_metadata(tmp_path: Path):
    recs = _sample_records(2)

    # 1. Formal mode rejects custom protocol and mismatched split protocol
    with pytest.raises(ValueError, match="--research-mode"):
        resolve_bge_protocol_spec("custom", "eval", device="cuda", dtype_name="bf16", batch_size=1, research_mode=False)
    with pytest.raises(ValueError, match="does not match formal historical protocol"):
        resolve_bge_protocol_spec("core_cpu_fp32_bs8", "crisislext26", research_mode=False)
    with pytest.raises(ValueError, match="does not match formal historical protocol"):
        resolve_bge_protocol_spec("external_gpu_bf16_bs1", "eval", research_mode=False)

    # 2. Formal external_gpu_bf16_bs1 MUST raise when CUDA is unavailable (no silent CPU downgrade, no cache left)
    out_fail = tmp_path / "ext_fail/bge_m3_embeddings.npz"
    with pytest.raises(RuntimeError, match="requires CUDA"):
        extract_bge_embeddings(
            recs,
            model_id="BAAI/bge-m3",
            out_path=out_fail,
            revision="5617a9f61b028005a4858fdac845db406aefb181",
            device="cuda",
            dtype_name="bf16",
            batch_size=1,
            research_mode=False,
            manifest_verified=True,
            protocol="external_gpu_bf16_bs1",
            protocol_verified=True,
            split="crisislext26",
            tokenizer_loader=lambda *a, **kw: None,
            model_loader=lambda *a, **kw: None,
            cuda_available_fn=lambda: False,
        )
    assert not out_fail.exists()

    # Pure-NumPy mock BGE tokenizer/model (works on CPU-only environments without torch installed)
    class _FakeEnc(dict):
        def to(self, dev):
            return self

    class _FakeTok:
        def __call__(self, texts, **kwargs):
            return _FakeEnc(input_ids=np.ones((len(texts), 3), dtype=np.int64))

    class _FakeBGE:
        def eval(self):
            return self

        def to(self, device=None, dtype=None):
            self.device = device
            self.dtype = dtype
            return self

        def __call__(self, **kwargs):
            bs = kwargs["input_ids"].shape[0]
            h = np.arange(1, bs * 3 * 8 + 1, dtype=np.float32).reshape(bs, 3, 8)
            return type("Out", (), {"last_hidden_state": h})()

    # 3. Research mode downgrade records ACTUAL cpu/fp32 (never falsely claims bf16/cuda) and protocol_verified=False
    out_res = tmp_path / "ext_research/bge_m3_embeddings.npz"
    meta_res = extract_bge_embeddings(
        recs,
        model_id="BAAI/bge-m3",
        out_path=out_res,
        revision="5617a9f61b028005a4858fdac845db406aefb181",
        device="cuda",
        dtype_name="bf16",
        batch_size=1,
        research_mode=True,
        manifest_verified=False,
        protocol="external_gpu_bf16_bs1",
        split="crisislext26",
        tokenizer_loader=lambda *a, **kw: _FakeTok(),
        model_loader=lambda *a, **kw: _FakeBGE(),
        cuda_available_fn=lambda: False,
    )
    assert meta_res["device"] == "cpu" and meta_res["dtype"] == "fp32"
    assert meta_res["protocol_verified"] is False and meta_res["research_mode"] is True
    z_res = np.load(out_res, allow_pickle=False)
    assert str(z_res["bge_device"].item()) == "cpu"
    assert str(z_res["bge_dtype"].item()) == "fp32"
    assert bool(z_res["research_mode"].item()) is True
    assert bool(z_res["manifest_verified"].item()) is False
    assert bool(z_res["protocol_verified"].item()) is False
    assert str(z_res["bge_revision"].item()) == "5617a9f61b028005a4858fdac845db406aefb181"

    # 4. Formal core_cpu_fp32_bs8 succeeds cleanly with manifest_verified=True and protocol_verified=True
    out_core = tmp_path / "core_formal/bge_m3_embeddings.npz"
    meta_core = extract_bge_embeddings(
        recs,
        model_id="BAAI/bge-m3",
        out_path=out_core,
        revision="5617a9f61b028005a4858fdac845db406aefb181",
        device="cpu",
        dtype_name="fp32",
        batch_size=8,
        research_mode=False,
        manifest_verified=True,
        protocol="core_cpu_fp32_bs8",
        protocol_verified=True,
        split="eval",
        tokenizer_loader=lambda *a, **kw: _FakeTok(),
        model_loader=lambda *a, **kw: _FakeBGE(),
        cuda_available_fn=lambda: False,
    )
    assert meta_core["device"] == "cpu" and meta_core["dtype"] == "fp32" and meta_core["batch_size"] == 8
    assert meta_core["manifest_verified"] is True and meta_core["protocol_verified"] is True


def test_fit_rejects_corrupted_hidden_states_and_research_caches_but_allows_legacy(tmp_path: Path):
    perm = np.array([0, 1], dtype=np.int64)
    good_hs = np.full((2, 2, 4), 0.25, dtype=np.float32)

    # 1. Missing hidden_states
    p_miss = tmp_path / "miss.npz"
    np.savez_compressed(p_miss, item_ids=np.array(["a", "b"]), layers=np.array([1, 2]))
    with pytest.raises(ValueError, match="missing 'hidden_states'"):
        validate_hidden_states_cache(np.load(p_miss, allow_pickle=False), perm, 2, p_miss)

    # 2. Incomplete hidden_states_complete=False or hidden_states_valid has False
    p_inc = tmp_path / "inc.npz"
    np.savez_compressed(
        p_inc,
        item_ids=np.array(["a", "b"]),
        layers=np.array([1, 2]),
        hidden_states=good_hs,
        hidden_states_complete=np.array(False),
    )
    with pytest.raises(ValueError, match="hidden_states_complete=False"):
        validate_hidden_states_cache(np.load(p_inc, allow_pickle=False), perm, 2, p_inc)

    p_val = tmp_path / "val_false.npz"
    np.savez_compressed(
        p_val,
        item_ids=np.array(["a", "b"]),
        layers=np.array([1, 2]),
        hidden_states=good_hs,
        hidden_states_valid=np.array([[True, True], [True, False]]),
    )
    with pytest.raises(ValueError, match="hidden_states_valid"):
        validate_hidden_states_cache(np.load(p_val, allow_pickle=False), perm, 2, p_val)

    # 3. NaN and all-zero hidden_states rejected by fit.py
    for bad_name, bad_val, pat in [("nan", np.nan, "non-finite"), ("zero", 0.0, "all-zero")]:
        arr = good_hs.copy()
        arr[1, 0, :] = bad_val
        p_bad = tmp_path / f"{bad_name}.npz"
        np.savez_compressed(p_bad, item_ids=np.array(["a", "b"]), layers=np.array([1, 2]), hidden_states=arr)
        with pytest.raises(ValueError, match=pat):
            validate_hidden_states_cache(np.load(p_bad, allow_pickle=False), perm, 2, p_bad)

    # 4. Research / unverified caches rejected in formal fit.py mode; allowed only with research_mode=True
    for tag_name, kw, pat in [
        ("res", {"research_mode": np.array(True)}, "research_mode=True"),
        ("unver", {"manifest_verified": np.array(False)}, "manifest_verified=False"),
        ("proto", {"protocol_verified": np.array(False)}, "protocol_verified=False"),
    ]:
        p_tag = tmp_path / f"tag_{tag_name}.npz"
        np.savez_compressed(p_tag, item_ids=np.array(["a", "b"]), **kw)
        z = np.load(p_tag, allow_pickle=False)
        with pytest.raises(ValueError, match=pat):
            validate_cache_provenance(z, p_tag, research_mode=False)
        prov = validate_cache_provenance(z, p_tag, research_mode=True)
        assert prov["is_legacy_archived_cache"] is False

    # 5. Legacy archived Level-B cache (lacking provenance flags) remains compatible in formal mode
    p_leg = tmp_path / "legacy_archived.npz"
    np.savez_compressed(p_leg, item_ids=np.array(["a", "b"]), layers=np.array([1, 2]), hidden_states=good_hs)
    z_leg = np.load(p_leg, allow_pickle=False)
    prov_leg = validate_cache_provenance(z_leg, p_leg, research_mode=False, allow_legacy_archived_cache=True)
    assert prov_leg["is_legacy_archived_cache"] is True
    hs_out, layers_out = validate_hidden_states_cache(z_leg, perm, 2, p_leg)
    assert hs_out.shape == (2, 2, 4) and layers_out == [1, 2]

    # 6. BGE embedding validation rejects all-zero or NaN rows
    with pytest.raises(ValueError, match="all-zero"):
        validate_bge_embeddings(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32), 2, tmp_path / "bge.npz")


def test_paired_comparisons_unified_state_fusion_nominal_naming():
    rows = list(csv.DictReader((REPO_ROOT / "results/paired_comparisons.csv").open(encoding="utf-8")))
    assert len(rows) == 384
    bare = [r for r in rows if r["comparison"].endswith(" vs State-Fusion")]
    assert bare == [], f"Found non-unified bare State-Fusion comparison names: {bare[:3]}"
    nom_core = [r for r in rows if r["dataset"] in ("Eval", "Temporal") and "State-Fusion (Nom)" in r["comparison"]]
    assert len(nom_core) == 48


def test_fit_provenance_propagation_and_formal_bundle_guard(tmp_path: Path):
    from scripts.fit import _combine_provenance, validate_bundle_provenance

    # 1. Research-mode training provenance propagates into bundle and blocks formal prediction
    fit_res = {
        "bge_provenance": {"research_mode": True, "manifest_verified": False, "protocol_verified": False, "is_legacy_archived_cache": False},
        "llm_provenance": {"research_mode": False, "manifest_verified": True, "protocol_verified": True, "is_legacy_archived_cache": False},
    }
    cal_ok = {
        "bge_provenance": {"research_mode": False, "manifest_verified": True, "protocol_verified": True, "is_legacy_archived_cache": False},
        "llm_provenance": {"research_mode": False, "manifest_verified": True, "protocol_verified": True, "is_legacy_archived_cache": False},
    }
    prov_res = _combine_provenance(fit_res, cal_ok, research_mode=False)
    assert prov_res["research_mode"] is True
    assert prov_res["manifest_verified"] is False
    assert prov_res["protocol_verified"] is False

    bundle_res = {"backbone": "Qwen2.5-7B", "provenance": prov_res}
    with pytest.raises(ValueError, match="research_mode=True"):
        validate_bundle_provenance(bundle_res, tmp_path / "b_res.json", research_mode=False)
    # Explicit research_mode=True permits exploratory prediction
    p_allowed = validate_bundle_provenance(bundle_res, tmp_path / "b_res.json", research_mode=True)
    assert p_allowed["research_mode"] is True and p_allowed["is_legacy_bundle"] is False

    # 2. Formal-mode verified provenance passes cleanly
    prov_formal = _combine_provenance(cal_ok, cal_ok, research_mode=False)
    assert prov_formal["research_mode"] is False
    assert prov_formal["manifest_verified"] is True
    assert prov_formal["protocol_verified"] is True
    p_ok = validate_bundle_provenance({"provenance": prov_formal}, tmp_path / "b_ok.json", research_mode=False)
    assert p_ok["manifest_verified"] is True and p_ok["protocol_verified"] is True

    # 3. Legacy formal bundle without provenance block remains compatible by default, rejected when disallowed
    p_leg = validate_bundle_provenance({"backbone": "Qwen2.5-7B"}, tmp_path / "b_leg.json", research_mode=False, allow_legacy_archived_cache=True)
    assert p_leg["is_legacy_bundle"] is True
    with pytest.raises(ValueError, match="missing provenance block"):
        validate_bundle_provenance({"backbone": "Qwen2.5-7B"}, tmp_path / "b_leg.json", research_mode=False, allow_legacy_archived_cache=False)
