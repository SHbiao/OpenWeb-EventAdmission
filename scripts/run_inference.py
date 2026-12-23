#!/usr/bin/env python3
"""GPU/CPU Inference Entrypoint: Frozen LLM Direct/Extraction logits, intermediate hidden states, and BGE-M3 embeddings.

Aligned with the formal experimental implementations (formal_gpu_inference_runner.py, dense.py,
prepare_signals.py, phase2_shared_inference.py, phase2_llm_inference.py):
  - Enforces public dehydrated manifest validation (IDs, split membership, order, canonical text
    SHA-256 strictly against repository data/, and structural metadata) unless --research-mode is set.
  - Supports exact historical BGE-M3 protocols:
      * core_cpu_fp32_bs8: CPU float32, batch_size=8 (matching core dense.py + prepare_signals.py).
      * external_gpu_bf16_bs1: CUDA bfloat16, batch_size=1 (matching phase2_shared_inference.py).
      * custom: Explicit --bge-device / --bge-dtype / --bge-batch-size overrides.
    Passes pinned BGE-M3 Hub revision (5617a9f61b028005a4858fdac845db406aefb181) to from_pretrained().
  - Verifies LLM config.json SHA-256 against configs/models.json (when loading local or cached config)
    and verifies exact yes/no single-token IDs before inference.
  - Exact Gemma3-12B loading via AutoModelForImageTextToText + AutoProcessor + gemma3_user_merge +
    native float32 hidden states, with NF4 quantization and dtype=torch.bfloat16 for non-quantized params.
  - Exact Extraction failure semantics matching infer_item(): any >4096-token prompt (generation or
    validity) or runtime exception maps to TECH_FAILURE / MODEL_ERROR; non-finite validity logits map
    to TECH_FAILURE / NON_FINITE_LOGIT; INVALID_SPANS never maps to VALID_EMPTY.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark_latency import (
    DEFAULT_PUBLIC_DATA_DIR,
    canonical_text_sha256,
    load_verified_records,
)
from src.baselines.prompts import (
    build_baseline_text,
    build_displayed_item,
    classify_extraction_state,
    deterministic_json_repair,
    parse_event_spans,
)

SPLIT_TO_PUBLIC_REL: Dict[str, str] = {
    "dev_fit": "core/dev_fit.jsonl",
    "dev_cal": "core/dev_cal.jsonl",
    "eval": "core/eval.jsonl",
    "temporal": "core/temporal.jsonl",
    "crisislext26": "external/crisislext26.jsonl",
    "rumoureval_reddit": "external/rumoureval_reddit.jsonl",
}


def safe_name(bb: str) -> str:
    return re.sub(r"[.-]", "_", bb)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_config_sha256(
    model_ref: str,
    expected_sha256: Optional[str],
    backbone_name: str,
    revision: Optional[str] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Verify config.json SHA-256 against the frozen formal config hash (matching BackboneEngine)."""
    if not expected_sha256:
        return {"verified": False, "actual_sha256": None, "reason": "no_expected_sha"}

    cfg_path: Optional[Path] = None
    cand = Path(model_ref)
    if cand.is_dir() and (cand / "config.json").is_file():
        cfg_path = cand / "config.json"
    else:
        try:
            from huggingface_hub import hf_hub_download

            kw: Dict[str, Any] = {"repo_id": model_ref, "filename": "config.json"}
            if revision:
                kw["revision"] = revision
            cfg_path = Path(hf_hub_download(**kw))
        except Exception as exc:
            if strict:
                raise RuntimeError(
                    f"{backbone_name}: unable to locate config.json for SHA-256 verification ({type(exc).__name__}: {exc}). "
                    "Pass --research-mode --skip-config-sha-check only for exploratory runs."
                ) from exc
            return {"verified": False, "actual_sha256": None, "reason": f"download_unavailable:{type(exc).__name__}"}

    actual = sha256_file(cfg_path)
    if actual != expected_sha256:
        if strict:
            raise RuntimeError(
                f"{backbone_name} config.json SHA-256 mismatch: expected {expected_sha256}, got {actual} ({cfg_path})"
            )
        return {"verified": False, "actual_sha256": actual, "reason": "sha_mismatch"}
    return {"verified": True, "actual_sha256": actual, "config_path": str(cfg_path)}


def resolve_bge_protocol(
    protocol: str,
    split: str,
    device: Optional[str] = None,
    dtype_name: Optional[str] = None,
    batch_size: Optional[int] = None,
) -> Tuple[str, str, int]:
    """Resolve BGE-M3 (device, dtype, batch_size) matching historical core/external protocols."""
    if protocol == "auto":
        protocol = "core_cpu_fp32_bs8" if split in ("dev_fit", "dev_cal", "eval", "temporal") else "external_gpu_bf16_bs1"
    if protocol == "core_cpu_fp32_bs8":
        return "cpu", "fp32", 8
    if protocol == "external_gpu_bf16_bs1":
        return "cuda", "bf16", 1
    if protocol == "custom":
        return (device or "cuda"), (dtype_name or "bf16"), int(batch_size or 1)
    raise ValueError(f"Unknown BGE protocol: {protocol}")


def load_verified_jsonl(
    path: Path,
    split: str,
    public_data_dir: Path = DEFAULT_PUBLIC_DATA_DIR,
    research_mode: bool = False,
    allow_unverified: bool = False,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Load reconstructed JSONL and verify strictly against the public dehydrated split manifest.

    In formal mode (research_mode=False), verifies:
      - Unique public IDs matching exact split membership & canonical order
      - Recomputed canonical_text_sha256(text) against public manifest text_sha256
      - Required structural metadata (published_utc, is_reply, is_quote, has_media)
    Never trusts local JSONL text_verified=True or self-reported hashes alone.
    """
    if split not in SPLIT_TO_PUBLIC_REL:
        raise ValueError(f"Unsupported split '{split}'. Expected one of {sorted(SPLIT_TO_PUBLIC_REL)}.")
    if allow_unverified and not research_mode:
        raise ValueError("--allow-unverified requires explicit --research-mode.")

    if not research_mode:
        manifest_path = public_data_dir / SPLIT_TO_PUBLIC_REL[split]
        return load_verified_records(
            path,
            dataset_label=split,
            allow_unverified=False,
            public_manifest_path=manifest_path,
        )

    # Exploratory research mode: still checks non-empty text and duplicate IDs; explicitly marked non-formal
    return load_verified_records(
        path,
        dataset_label=split,
        allow_unverified=allow_unverified,
        public_manifest_path=None,
    )


def run_extraction_logic(
    rec: Dict[str, Any],
    gen_fn: Callable[[str], str],
    score_validity_fn: Callable[[str], float],
    prompts_cfg: Dict[str, str],
    enable_repair_retry: bool = False,
) -> Tuple[float, str, str]:
    """Pure extraction + validity state machine matching formal_gpu_inference_runner.py infer_item().

    Any ValueError (including >4096-token generation or candidate validity input) or runtime
    exception maps cleanly to (nan, 'TECH_FAILURE', 'MODEL_ERROR'). Non-finite validity logits
    map to (nan, 'TECH_FAILURE', 'NON_FINITE_LOGIT'). INVALID_SPANS never maps to VALID_EMPTY.
    """
    body = rec["text"]
    try:
        raw_out = gen_fn(prompts_cfg["extraction_candidate_prompt"].format(body=body))
        spans, gen_status, _ = parse_event_spans(raw_out, body)
        if enable_repair_retry and gen_status in ("INVALID_JSON", "INVALID_SCHEMA", "INVALID_SPANS") and not spans:
            spans, gen_status, _ = deterministic_json_repair(raw_out, body)
        if enable_repair_retry and gen_status in ("INVALID_JSON", "INVALID_SCHEMA", "INVALID_SPANS") and not spans:
            retry_user = prompts_cfg["extraction_candidate_prompt"].format(body=body) + prompts_cfg["extraction_retry_suffix"]
            r_raw = gen_fn(retry_user)
            spans, gen_status, _ = deterministic_json_repair(r_raw, body)

        val_logits: List[float] = []
        for sp in spans:
            at = body.index(sp)
            marked = body[:at] + "<target>" + sp + "</target>" + body[at + len(sp) :]
            v_disp = build_displayed_item(dict(rec, text=marked))
            vl = float(score_validity_fn(prompts_cfg["extraction_validity_prompt"].format(text=v_disp)))
            if math.isfinite(vl):
                val_logits.append(vl)

        state, subtype = classify_extraction_state(spans, gen_status, val_logits)
        score = float(max(val_logits)) if state == "VALID_SCORE" else float("nan")
        return score, state, subtype
    except Exception:
        return float("nan"), "TECH_FAILURE", "MODEL_ERROR"


def extract_bge_embeddings(
    records: List[Dict[str, Any]],
    model_id: str,
    out_path: Path,
    revision: Optional[str] = None,
    device: str = "cpu",
    dtype_name: str = "fp32",
    batch_size: int = 8,
    max_length: int = 8192,
    research_mode: bool = False,
    manifest_verified: bool = True,
) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    use_device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    load_kw: Dict[str, Any] = {"trust_remote_code": False}
    if revision and not Path(model_id).exists():
        load_kw["revision"] = revision
    tok = AutoTokenizer.from_pretrained(model_id, **load_kw)
    model = AutoModel.from_pretrained(model_id, **load_kw).eval()
    if use_device == "cuda" and dtype_name == "bf16":
        model = model.to(device="cuda", dtype=torch.bfloat16)
    else:
        model = model.to(device=use_device, dtype=torch.float32)

    texts = [build_baseline_text(r) for r in records]
    vecs = np.zeros((len(records), 1024), dtype=np.float32)
    bs = max(1, int(batch_size))
    with torch.inference_mode():
        for start in range(0, len(texts), bs):
            chunk = texts[start : start + bs]
            enc = tok(chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(use_device)
            x = model(**enc).last_hidden_state[:, 0].float()
            x = torch.nn.functional.normalize(x, dim=-1)
            vecs[start : start + len(chunk)] = x.cpu().numpy()

    if not np.all(np.isfinite(vecs)):
        raise ValueError("Non-finite BGE-M3 embeddings detected.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        item_ids=np.array([r["id"] for r in records]),
        embeddings=vecs,
        research_mode=np.array(bool(research_mode)),
        manifest_verified=np.array(bool(manifest_verified)),
        bge_device=np.array(use_device),
        bge_dtype=np.array(dtype_name),
        bge_batch_size=np.array(bs, dtype=np.int32),
    )
    print(f"[BGE-M3 | {use_device}/{dtype_name}/bs={bs} | rev={revision}] Saved {vecs.shape} -> {out_path}")


def run_llm_backbone(
    records: List[Dict[str, Any]],
    backbone_name: str,
    models_cfg: Dict[str, Any],
    prompts_cfg: Dict[str, str],
    out_dir: Path,
    model_path_override: Optional[str] = None,
    mode: str = "all",
    layer_mode: str = "all",
    enable_repair_retry: bool = False,
    research_mode: bool = False,
    manifest_verified: bool = True,
    skip_config_sha_check: bool = False,
) -> None:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    bb_cfg = models_cfg["backbones"][backbone_name]
    model_ref = model_path_override or bb_cfg["model_id"]
    verify_model_config_sha256(
        model_ref=model_ref,
        expected_sha256=bb_cfg.get("config_sha256"),
        backbone_name=backbone_name,
        revision=bb_cfg.get("hub_revision"),
        strict=not (research_mode and skip_config_sha_check),
    )

    qcfg = models_cfg["quantization"]
    bnb = BitsAndBytesConfig(
        load_in_4bit=bool(qcfg["load_in_4bit"]),
        bnb_4bit_quant_type=qcfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=bool(qcfg["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=getattr(torch, qcfg["bnb_4bit_compute_dtype"]),
    )

    if bb_cfg.get("model_class") == "AutoModelForImageTextToText":
        processor = AutoProcessor.from_pretrained(model_ref, trust_remote_code=False)
        tok = processor.tokenizer
        model_cls = AutoModelForImageTextToText
    else:
        tok = AutoTokenizer.from_pretrained(model_ref, trust_remote_code=False)
        model_cls = AutoModelForCausalLM

    yes_ids = tok.encode("yes", add_special_tokens=False)
    no_ids = tok.encode("no", add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise RuntimeError(f"{backbone_name}: non-single yes/no tokenization yes={yes_ids} no={no_ids}")
    if yes_ids[0] != int(bb_cfg["expected_yes_id"]) or no_ids[0] != int(bb_cfg["expected_no_id"]):
        raise RuntimeError(
            f"{backbone_name}: yes/no token IDs ({yes_ids[0]}, {no_ids[0]}) != expected "
            f"({bb_cfg['expected_yes_id']}, {bb_cfg['expected_no_id']})"
        )
    yes_id, no_id = yes_ids[0], no_ids[0]

    model = model_cls.from_pretrained(
        model_ref,
        quantization_config=bnb,
        device_map={"": "cuda:0"},
        dtype=torch.bfloat16,
        attn_implementation=models_cfg["decoding"].get("attn_implementation", "sdpa"),
        trust_remote_code=False,
    ).eval()

    layers = [int(bb_cfg["selected_layer"])] if layer_mode == "selected" else [int(x) for x in bb_cfg["candidate_layers"]]
    save_fp32 = (backbone_name == "Gemma3-12B") or (bb_cfg.get("hidden_state_dtype") == "float32")
    np_dtype = np.float32 if save_fp32 else np.float16
    th_dtype = torch.float32 if save_fp32 else torch.float16
    text_cfg = getattr(model.config, "text_config", model.config)
    h_dim = int(text_cfg.hidden_size)
    chat_mode = bb_cfg.get("chat_mode", "standard")
    max_input_tokens = int(models_cfg["decoding"].get("max_input_tokens", 4096))

    def format_chat(system_msg: str, user_msg: str) -> str:
        if chat_mode == "gemma3_user_merge":
            msgs = [{"role": "user", "content": system_msg + "\n\n" + user_msg}]
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        msgs = [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]
        if chat_mode == "qwen3_no_think":
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def encode_strict(system_msg: str, user_msg: str):
        rendered = format_chat(system_msg, user_msg)
        enc = tok(rendered, return_tensors="pt", add_special_tokens=False)
        if int(enc["input_ids"].shape[-1]) > max_input_tokens:
            raise ValueError(f"Input exceeds {max_input_tokens} tokens: {int(enc['input_ids'].shape[-1])}")
        return {k: v.to("cuda") for k, v in enc.items()}

    def score_binary_logit(user_msg: str) -> float:
        enc_dev = encode_strict(prompts_cfg["system_binary"], user_msg)
        with torch.inference_mode():
            logits = model(**enc_dev, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        return float((logits[yes_id] - logits[no_id]).cpu())

    def run_gen_call(user_msg: str) -> str:
        e_dev = encode_strict(prompts_cfg["system_extraction"], user_msg)
        in_tok = int(e_dev["input_ids"].shape[-1])
        with torch.inference_mode():
            gen = model.generate(**e_dev, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(gen[0, in_tok:], skip_special_tokens=True)

    n = len(records)
    direct_logits = np.full(n, np.nan, dtype=np.float64)
    validity_logits = np.full(n, np.nan, dtype=np.float64)
    ext_states: List[str] = []
    ext_subtypes: List[str] = []
    hs_arr = np.zeros((n, len(layers), h_dim), dtype=np_dtype) if mode in ("all", "layerprobe") else None

    t0 = time.perf_counter()
    for idx, rec in enumerate(records):
        disp = build_displayed_item(rec)
        dir_rendered = format_chat(prompts_cfg["system_binary"], prompts_cfg["direct_prompt"].format(text=disp))
        enc = tok(dir_rendered, return_tensors="pt", add_special_tokens=False)
        in_len = int(enc["input_ids"].shape[-1])

        if mode in ("all", "direct", "layerprobe"):
            if in_len > max_input_tokens:
                # Strict >4096 MISSING_SCORE for Direct; head-3584 + tail-512 truncation solely for LayerProbe
                if mode in ("all", "layerprobe") and hs_arr is not None:
                    ids = enc["input_ids"]
                    enc_lp = {"input_ids": torch.cat([ids[:, :3584], ids[:, -512:]], dim=1).to("cuda")}
                    enc_lp["attention_mask"] = torch.ones_like(enc_lp["input_ids"])
                    with torch.inference_mode():
                        out = model(**enc_lp, use_cache=False, output_hidden_states=True)
                    for li, lnum in enumerate(layers):
                        vec = out.hidden_states[lnum][0, -1].to(torch.float32).cpu().numpy()
                        if not np.all(np.isfinite(vec)):
                            raise ValueError(f"Non-finite truncated hidden state at idx={idx}, layer={lnum} ({backbone_name})")
                        hs_arr[idx, li, :] = vec.astype(np_dtype)
            else:
                try:
                    enc_dev = {k: v.to("cuda") for k, v in enc.items()}
                    need_hs = mode in ("all", "layerprobe") and hs_arr is not None
                    with torch.inference_mode():
                        out = model(**enc_dev, use_cache=False, output_hidden_states=need_hs)
                    logits = out.logits[0, -1].float()
                    d_val = float((logits[yes_id] - logits[no_id]).cpu())
                    if math.isfinite(d_val):
                        direct_logits[idx] = d_val
                    if need_hs:
                        for li, lnum in enumerate(layers):
                            vec = out.hidden_states[lnum][0, -1].to(th_dtype).cpu().numpy()
                            if not np.all(np.isfinite(vec)):
                                raise ValueError(f"Non-finite hidden state at idx={idx}, layer={lnum} ({backbone_name})")
                            hs_arr[idx, li, :] = vec
                except Exception:
                    direct_logits[idx] = float("nan")

        if mode in ("all", "extraction"):
            v_score, state, subtype = run_extraction_logic(
                rec, run_gen_call, score_binary_logit, prompts_cfg, enable_repair_retry=enable_repair_retry
            )
            validity_logits[idx] = v_score
            ext_states.append(state)
            ext_subtypes.append(subtype)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_dict: Dict[str, Any] = {
        "item_ids": np.array([r["id"] for r in records]),
        "direct_logits": direct_logits,
        "validity_logits": validity_logits,
        "layers": np.array(layers, dtype=np.int32),
        "research_mode": np.array(bool(research_mode)),
        "manifest_verified": np.array(bool(manifest_verified)),
    }
    if ext_states:
        save_dict["ext_states"] = np.array(ext_states)
        save_dict["ext_subtypes"] = np.array(ext_subtypes)
    if hs_arr is not None:
        save_dict["hidden_states"] = hs_arr
    out_file = out_dir / f"{safe_name(backbone_name)}_raw_outputs.npz"
    np.savez_compressed(out_file, **save_dict)
    print(f"[{backbone_name}] Saved {n} items (layers={layers}) in {time.perf_counter() - t0:.1f}s -> {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen inference into per-split cache subdirectories.")
    parser.add_argument("--input-jsonl", type=Path, required=True, help="Reconstructed JSONL with verified non-null text.")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Root cache directory (outputs written under <cache-dir>/<split>/).")
    parser.add_argument("--split", type=str, required=True, choices=sorted(SPLIT_TO_PUBLIC_REL.keys()))
    parser.add_argument("--backbone", type=str, default="Qwen2.5-7B", help="Backbone name from configs/models.json or 'BGE-M3'.")
    parser.add_argument("--model-path", type=str, default=None, help="Optional local model directory overriding configs/models.json model_id.")
    parser.add_argument("--mode", choices=["all", "direct", "extraction", "layerprobe"], default="all")
    parser.add_argument("--layer-mode", choices=["selected", "all"], default="all", help="'all' extracts 7 candidate layers for CV; 'selected' extracts only frozen best_layer.")
    parser.add_argument(
        "--bge-protocol",
        choices=["auto", "core_cpu_fp32_bs8", "external_gpu_bf16_bs1", "custom"],
        default="auto",
        help="'auto' uses core_cpu_fp32_bs8 for core splits and external_gpu_bf16_bs1 for external splits.",
    )
    parser.add_argument("--bge-device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--bge-dtype", choices=["bf16", "fp32"], default=None)
    parser.add_argument("--bge-batch-size", type=int, default=None)
    parser.add_argument("--public-data-dir", type=Path, default=DEFAULT_PUBLIC_DATA_DIR, help="Repository public dehydrated data/ directory for manifest verification.")
    parser.add_argument("--research-mode", action="store_true", help="Explicit non-formal exploratory mode (disables strict public split manifest enforcement).")
    parser.add_argument("--allow-unverified", action="store_true", help="Research-mode only: allow records with unverified text hashes.")
    parser.add_argument("--skip-config-sha-check", action="store_true", help="Research-mode only: skip strict LLM config.json SHA-256 verification.")
    args = parser.parse_args()

    models_cfg = json.loads((REPO_ROOT / "configs/models.json").read_text(encoding="utf-8"))
    prompts_cfg = json.loads((REPO_ROOT / "configs/prompts.json").read_text(encoding="utf-8"))
    records, verified = load_verified_jsonl(
        args.input_jsonl,
        split=args.split,
        public_data_dir=args.public_data_dir,
        research_mode=args.research_mode,
        allow_unverified=args.allow_unverified,
    )
    split_dir = args.cache_dir / args.split

    if args.backbone == "BGE-M3":
        bge_dev, bge_dt, bge_bs = resolve_bge_protocol(
            args.bge_protocol, args.split, device=args.bge_device, dtype_name=args.bge_dtype, batch_size=args.bge_batch_size
        )
        extract_bge_embeddings(
            records,
            args.model_path or models_cfg["encoder"]["model_id"],
            split_dir / "bge_m3_embeddings.npz",
            revision=models_cfg["encoder"].get("revision"),
            device=bge_dev,
            dtype_name=bge_dt,
            batch_size=bge_bs,
            max_length=int(models_cfg["encoder"].get("max_length", 8192)),
            research_mode=args.research_mode,
            manifest_verified=(verified and not args.research_mode),
        )
    else:
        if args.backbone not in models_cfg["backbones"]:
            raise ValueError(f"Unknown backbone '{args.backbone}'. Choose from: {list(models_cfg['backbones'].keys())}")
        run_llm_backbone(
            records,
            args.backbone,
            models_cfg,
            prompts_cfg,
            split_dir,
            model_path_override=args.model_path,
            mode=args.mode,
            layer_mode=args.layer_mode,
            research_mode=args.research_mode,
            manifest_verified=(verified and not args.research_mode),
            skip_config_sha_check=args.skip_config_sha_check,
        )


if __name__ == "__main__":
    main()
