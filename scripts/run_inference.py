#!/usr/bin/env python3
"""GPU/CPU Inference Entrypoint: Frozen LLM Direct/Extraction logits, intermediate hidden states, and BGE-M3 embeddings.

Aligned with the formal experimental implementations (formal_gpu_inference_runner.py, dense.py,
prepare_signals.py, phase2_shared_inference.py, phase2_llm_inference.py):
  - Enforces public dehydrated manifest validation (IDs, split membership, order, canonical text
    SHA-256 strictly against repository data/, and structural metadata) unless --research-mode is set.
  - Supports exact historical BGE-M3 protocols:
      * core_cpu_fp32_bs8: CPU float32, batch_size=8 (matching core dense.py + prepare_signals.py).
      * external_gpu_bf16_bs1: CUDA bfloat16, batch_size=1 (matching phase2_shared_inference.py).
      * custom: Explicit --bge-device / --bge-dtype / --bge-batch-size overrides (research-mode only).
    Passes pinned BGE-M3 Hub revision (5617a9f61b028005a4858fdac845db406aefb181) to from_pretrained().
    Refuses silent CUDA->CPU fallback in formal mode and always records actual runtime device/dtype/
    batch_size/revision/protocol and distinct manifest_verified vs. protocol_verified provenance flags.
  - Verifies LLM config.json SHA-256 against configs/models.json (when loading local or cached config)
    and verifies exact yes/no single-token IDs before inference.
  - Exact Gemma3-12B loading via AutoModelForImageTextToText + AutoProcessor + gemma3_user_merge +
    native float32 hidden states, with NF4 quantization and dtype=torch.bfloat16 for non-quantized params.
  - Strict hidden-state integrity: initializes LayerProbe hidden states as NaN with explicit per-item/
    per-layer validity tracking; rejects forward exceptions, missing layers, non-finite values, or
    all-zero vectors in both regular and >4096 truncated branches; writes caches atomically only after
    full completeness validation.
  - Exact Extraction failure semantics matching infer_item(): any >4096-token prompt (generation or
    validity) or runtime exception maps to TECH_FAILURE / MODEL_ERROR; non-finite validity logits map
    to TECH_FAILURE / NON_FINITE_LOGIT; INVALID_SPANS never maps to VALID_EMPTY.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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

CORE_SPLITS = ("dev_fit", "dev_cal", "eval", "temporal")
EXTERNAL_SPLITS = ("crisislext26", "rumoureval_reddit")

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


def _atomic_savez_compressed(out_path: Path, **arrays: Any) -> None:
    """Write .npz atomically so failed or interrupted runs never leave an apparently complete cache."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.tmp.{os.getpid()}.npz")
    try:
        with tmp_path.open("wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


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


def expected_formal_bge_protocol(split: str) -> str:
    if split in CORE_SPLITS:
        return "core_cpu_fp32_bs8"
    if split in EXTERNAL_SPLITS:
        return "external_gpu_bf16_bs1"
    raise ValueError(f"Unsupported split '{split}'. Expected one of {sorted(SPLIT_TO_PUBLIC_REL)}.")


def resolve_bge_protocol_spec(
    protocol: str,
    split: str,
    device: Optional[str] = None,
    dtype_name: Optional[str] = None,
    batch_size: Optional[int] = None,
    research_mode: bool = False,
) -> Dict[str, Any]:
    """Resolve BGE-M3 runtime spec and enforce formal split-protocol alignment."""
    expected_proto = expected_formal_bge_protocol(split)
    has_overrides = (device is not None) or (dtype_name is not None) or (batch_size is not None)

    if protocol == "auto":
        if has_overrides:
            if not research_mode:
                raise ValueError(
                    "Custom BGE-M3 device/dtype/batch_size overrides require --bge-protocol custom and --research-mode."
                )
            resolved_proto = "custom"
        else:
            resolved_proto = expected_proto
    else:
        resolved_proto = protocol

    if resolved_proto not in ("core_cpu_fp32_bs8", "external_gpu_bf16_bs1", "custom"):
        raise ValueError(f"Unknown BGE protocol: {protocol}")

    if resolved_proto == "custom":
        if not research_mode:
            raise ValueError(
                "Custom BGE-M3 protocol (--bge-protocol custom or custom device/dtype/batch_size) "
                "is permitted only in --research-mode."
            )
        dev = device or "cuda"
        dt = dtype_name or "bf16"
        bs = int(batch_size or 1)
    else:
        if has_overrides:
            raise ValueError(
                f"Device/dtype/batch_size overrides cannot be combined with fixed protocol '{resolved_proto}'. "
                "Use --bge-protocol custom --research-mode for exploratory overrides."
            )
        if resolved_proto != expected_proto and not research_mode:
            raise ValueError(
                f"BGE-M3 protocol '{resolved_proto}' does not match formal historical protocol "
                f"'{expected_proto}' for split '{split}'. Pass --research-mode for exploratory runs."
            )
        if resolved_proto == "core_cpu_fp32_bs8":
            dev, dt, bs = "cpu", "fp32", 8
        else:
            dev, dt, bs = "cuda", "bf16", 1

    protocol_matches_formal = (not research_mode) and (resolved_proto == expected_proto)
    return {
        "protocol": resolved_proto,
        "expected_formal_protocol": expected_proto,
        "device": dev,
        "dtype": dt,
        "batch_size": bs,
        "protocol_verified": protocol_matches_formal,
    }


def resolve_bge_protocol(
    protocol: str,
    split: str,
    device: Optional[str] = None,
    dtype_name: Optional[str] = None,
    batch_size: Optional[int] = None,
    research_mode: bool = False,
) -> Tuple[str, str, int]:
    """Resolve BGE-M3 (device, dtype, batch_size) matching historical core/external protocols."""
    spec = resolve_bge_protocol_spec(
        protocol=protocol,
        split=split,
        device=device,
        dtype_name=dtype_name,
        batch_size=batch_size,
        research_mode=research_mode,
    )
    return spec["device"], spec["dtype"], spec["batch_size"]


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


def _tensor_to_numpy(val: Any, dtype_obj: Any = None) -> np.ndarray:
    """Convert a torch.Tensor or numpy array to a 1D numpy vector without altering numerical semantics."""
    if hasattr(val, "detach"):
        t = val.detach()
        if dtype_obj is not None:
            t = t.to(dtype_obj)
        return t.cpu().numpy()
    arr = np.asarray(val)
    if dtype_obj is not None and isinstance(dtype_obj, (type, np.dtype)):
        arr = arr.astype(dtype_obj)
    return arr


def extract_and_validate_hidden_states(
    out: Any,
    layers: List[int],
    h_dim: int,
    th_dtype: Any,
    np_dtype: Any,
    idx: int,
    item_id: str,
    backbone_name: str,
    branch_name: str,
) -> np.ndarray:
    """Extract and strictly validate all requested layer vectors for a single record.

    Raises RuntimeError/ValueError on missing hidden_states, missing layers, wrong vector shape,
    non-finite values (NaN/Inf before or after casting), or invalid all-zero vectors.
    """
    hs_tuple = getattr(out, "hidden_states", None)
    if hs_tuple is None:
        raise RuntimeError(
            f"{backbone_name}: missing output.hidden_states at idx={idx} (id={item_id}, branch={branch_name})."
        )
    row_vecs = np.full((len(layers), h_dim), np.nan, dtype=np_dtype)
    for li, lnum in enumerate(layers):
        if lnum < 0 or lnum >= len(hs_tuple) or hs_tuple[lnum] is None:
            raise RuntimeError(
                f"{backbone_name}: missing requested hidden_state layer={lnum} "
                f"(available={len(hs_tuple)}) at idx={idx} (id={item_id}, branch={branch_name})."
            )
        layer_tensor = hs_tuple[lnum]
        last_tok = layer_tensor[0, -1]
        vec_f32 = _tensor_to_numpy(last_tok, None).astype(np.float32, copy=False)
        if vec_f32.shape != (h_dim,):
            raise ValueError(
                f"{backbone_name}: hidden state shape mismatch at idx={idx}, layer={lnum} "
                f"(expected ({h_dim},), got {vec_f32.shape})."
            )
        if not np.all(np.isfinite(vec_f32)):
            raise ValueError(
                f"{backbone_name}: non-finite hidden state at idx={idx} (id={item_id}), layer={lnum}, branch={branch_name}."
            )
        vec_cast = _tensor_to_numpy(last_tok, th_dtype).astype(np_dtype, copy=False)
        if not np.all(np.isfinite(vec_cast)):
            raise ValueError(
                f"{backbone_name}: non-finite cast hidden state ({np_dtype}) at idx={idx} (id={item_id}), "
                f"layer={lnum}, branch={branch_name}."
            )
        if bool(np.all(vec_cast == 0)):
            raise ValueError(
                f"{backbone_name}: invalid all-zero hidden state at idx={idx} (id={item_id}), "
                f"layer={lnum}, branch={branch_name}."
            )
        row_vecs[li, :] = vec_cast
    return row_vecs


def run_llm_backbone_loop(
    records: List[Dict[str, Any]],
    backbone_name: str,
    layers: List[int],
    h_dim: int,
    np_dtype: Any,
    th_dtype: Any,
    max_input_tokens: int,
    mode: str,
    prompts_cfg: Dict[str, str],
    format_chat_fn: Callable[[str, str], str],
    tokenize_fn: Callable[[str], Dict[str, Any]],
    forward_fn: Callable[[Dict[str, Any], bool], Any],
    yes_id: int,
    no_id: int,
    gen_fn: Optional[Callable[[str], str]] = None,
    score_validity_fn: Optional[Callable[[str], float]] = None,
    enable_repair_retry: bool = False,
    truncate_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    to_device_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    truncated_th_dtype: Any = None,
) -> Dict[str, Any]:
    """Execute per-item frozen inference with strict hidden-state completeness & validity checks.

    - In mode in ('all', 'layerprobe'), hs_arr is initialized with NaN and explicit hs_valid=False;
      any forward error, missing layer, non-finite value, or all-zero vector in either regular or
      >4096 truncated branches raises immediately and never leaves partial/zero representations.
    - In standalone mode=='direct', forward errors preserve formal missing-score (NaN) semantics.
    - In mode in ('all', 'extraction'), Extraction failures preserve formal state classification.
    """
    n = len(records)
    need_hs = mode in ("all", "layerprobe")
    direct_logits = np.full(n, np.nan, dtype=np.float64)
    validity_logits = np.full(n, np.nan, dtype=np.float64)
    ext_states: List[str] = []
    ext_subtypes: List[str] = []
    hs_arr = np.full((n, len(layers), h_dim), np.nan, dtype=np_dtype) if need_hs else None
    hs_valid = np.zeros((n, len(layers)), dtype=bool) if need_hs else None

    if to_device_fn is None:
        to_device_fn = lambda d: d
    if truncate_fn is None:
        def _default_truncate(enc: Dict[str, Any]) -> Dict[str, Any]:
            ids = enc["input_ids"]
            if hasattr(ids, "shape") and hasattr(ids, "new_ones"):
                import torch

                trunc_ids = torch.cat([ids[:, :3584], ids[:, -512:]], dim=1)
                return {"input_ids": trunc_ids, "attention_mask": torch.ones_like(trunc_ids)}
            trunc_ids = np.concatenate([ids[:, :3584], ids[:, -512:]], axis=1)
            return {"input_ids": trunc_ids, "attention_mask": np.ones_like(trunc_ids)}

        truncate_fn = _default_truncate

    for idx, rec in enumerate(records):
        item_id = str(rec["id"])
        if mode in ("all", "direct", "layerprobe"):
            disp = build_displayed_item(rec)
            dir_rendered = format_chat_fn(prompts_cfg["system_binary"], prompts_cfg["direct_prompt"].format(text=disp))
            enc = tokenize_fn(dir_rendered)
            in_len = int(enc["input_ids"].shape[-1])

            if in_len > max_input_tokens:
                # Strict >4096 MISSING_SCORE for Direct; head-3584 + tail-512 truncation solely for LayerProbe
                direct_logits[idx] = float("nan")
                if need_hs and hs_arr is not None and hs_valid is not None:
                    try:
                        enc_lp = to_device_fn(truncate_fn(enc))
                        out = forward_fn(enc_lp, True)
                    except Exception as exc:
                        raise RuntimeError(
                            f"{backbone_name}: truncated forward failed at idx={idx} (id={item_id}, "
                            f"in_len={in_len}): {type(exc).__name__}: {exc}"
                        ) from exc
                    hs_arr[idx, :, :] = extract_and_validate_hidden_states(
                        out=out,
                        layers=layers,
                        h_dim=h_dim,
                        th_dtype=truncated_th_dtype,
                        np_dtype=np_dtype,
                        idx=idx,
                        item_id=item_id,
                        backbone_name=backbone_name,
                        branch_name="truncated",
                    )
                    hs_valid[idx, :] = True
            else:
                if mode == "direct":
                    try:
                        enc_dev = to_device_fn(enc)
                        out = forward_fn(enc_dev, False)
                        logits = _tensor_to_numpy(out.logits[0, -1], None).astype(np.float32, copy=False)
                        d_val = float(logits[yes_id] - logits[no_id])
                        direct_logits[idx] = d_val if math.isfinite(d_val) else float("nan")
                    except Exception:
                        direct_logits[idx] = float("nan")
                else:
                    # mode in ("all", "layerprobe"): never swallow forward/hidden-state errors
                    try:
                        enc_dev = to_device_fn(enc)
                        out = forward_fn(enc_dev, True)
                    except Exception as exc:
                        raise RuntimeError(
                            f"{backbone_name}: forward failed at idx={idx} (id={item_id}, "
                            f"mode={mode}): {type(exc).__name__}: {exc}"
                        ) from exc

                    if mode == "all":
                        logits_raw = getattr(out, "logits", None)
                        if logits_raw is None:
                            raise RuntimeError(
                                f"{backbone_name}: missing output.logits at idx={idx} (id={item_id}, mode='all')."
                            )
                        logits = _tensor_to_numpy(logits_raw[0, -1], None).astype(np.float32, copy=False)
                        d_val = float(logits[yes_id] - logits[no_id])
                        direct_logits[idx] = d_val if math.isfinite(d_val) else float("nan")

                    assert hs_arr is not None and hs_valid is not None
                    hs_arr[idx, :, :] = extract_and_validate_hidden_states(
                        out=out,
                        layers=layers,
                        h_dim=h_dim,
                        th_dtype=th_dtype,
                        np_dtype=np_dtype,
                        idx=idx,
                        item_id=item_id,
                        backbone_name=backbone_name,
                        branch_name="regular",
                    )
                    hs_valid[idx, :] = True

        if mode in ("all", "extraction"):
            if gen_fn is None or score_validity_fn is None:
                raise ValueError("Extraction mode requires gen_fn and score_validity_fn.")
            v_score, state, subtype = run_extraction_logic(
                rec, gen_fn, score_validity_fn, prompts_cfg, enable_repair_retry=enable_repair_retry
            )
            validity_logits[idx] = v_score
            ext_states.append(state)
            ext_subtypes.append(subtype)

    if need_hs:
        assert hs_arr is not None and hs_valid is not None
        if hs_valid.shape != (n, len(layers)) or not bool(np.all(hs_valid)):
            n_missing = int(np.sum(~hs_valid))
            raise RuntimeError(
                f"{backbone_name}: incomplete hidden-state extraction ({n_missing} missing item-layer entries)."
            )
        if not bool(np.all(np.isfinite(hs_arr))):
            raise RuntimeError(f"{backbone_name}: non-finite values found in hidden_states after loop.")
        if bool(np.any(np.all(hs_arr == 0, axis=-1))):
            raise RuntimeError(f"{backbone_name}: invalid all-zero hidden_states vector found after loop.")

    result: Dict[str, Any] = {
        "direct_logits": direct_logits,
        "validity_logits": validity_logits,
        "ext_states": ext_states,
        "ext_subtypes": ext_subtypes,
        "hidden_states": hs_arr,
        "hidden_states_valid": hs_valid,
    }
    return result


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
    protocol: Optional[str] = None,
    protocol_verified: Optional[bool] = None,
    split: Optional[str] = None,
    tokenizer_loader: Optional[Callable[..., Any]] = None,
    model_loader: Optional[Callable[..., Any]] = None,
    cuda_available_fn: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    torch = None
    if tokenizer_loader is None or model_loader is None or cuda_available_fn is None:
        import torch as _torch

        torch = _torch
        if tokenizer_loader is None or model_loader is None:
            from transformers import AutoModel, AutoTokenizer

            if tokenizer_loader is None:
                tokenizer_loader = AutoTokenizer.from_pretrained
            if model_loader is None:
                model_loader = AutoModel.from_pretrained

    cuda_avail = bool(cuda_available_fn()) if cuda_available_fn is not None else bool(torch.cuda.is_available())
    resolved_protocol = protocol or ("core_cpu_fp32_bs8" if (device == "cpu" and dtype_name == "fp32" and int(batch_size) == 8) else (
        "external_gpu_bf16_bs1" if (device == "cuda" and dtype_name == "bf16" and int(batch_size) == 1) else "custom"
    ))

    if split is not None:
        expected_proto = expected_formal_bge_protocol(split)
        if not research_mode and resolved_protocol != expected_proto:
            raise ValueError(
                f"BGE-M3 protocol '{resolved_protocol}' does not match formal historical protocol "
                f"'{expected_proto}' for split '{split}'. Pass --research-mode for exploratory runs."
            )

    bf16_dtype = torch.bfloat16 if torch is not None else "bfloat16"
    fp32_dtype = torch.float32 if torch is not None else "float32"

    if device == "cuda" and not cuda_avail:
        if not research_mode:
            raise RuntimeError(
                f"BGE-M3 formal protocol '{resolved_protocol}' requires CUDA, but CUDA is unavailable. "
                "Silent downgrade to CPU FP32 is forbidden outside --research-mode."
            )
        actual_device = "cpu"
        actual_dtype = "fp32"
        actual_torch_dtype = fp32_dtype
        downgraded = True
    elif device == "cuda" and dtype_name == "bf16":
        actual_device = "cuda"
        actual_dtype = "bf16"
        actual_torch_dtype = bf16_dtype
        downgraded = False
    elif device == "cuda" and dtype_name == "fp32":
        if not research_mode:
            raise ValueError(
                "BGE-M3 CUDA fp32 is not a formal historical protocol; pass --research-mode for exploratory runs."
            )
        actual_device = "cuda"
        actual_dtype = "fp32"
        actual_torch_dtype = fp32_dtype
        downgraded = False
    elif device == "cpu" and dtype_name == "fp32":
        actual_device = "cpu"
        actual_dtype = "fp32"
        actual_torch_dtype = fp32_dtype
        downgraded = False
    else:
        if not research_mode:
            raise ValueError(
                f"Unsupported formal BGE-M3 (device={device}, dtype={dtype_name}). Pass --research-mode for exploratory runs."
            )
        actual_device = "cpu"
        actual_dtype = "fp32"
        actual_torch_dtype = fp32_dtype
        downgraded = (dtype_name != "fp32") or (device != "cpu")

    bs = max(1, int(batch_size))
    if research_mode or downgraded:
        actual_protocol_verified = False
    elif protocol_verified is not None:
        actual_protocol_verified = bool(protocol_verified)
    else:
        actual_protocol_verified = (
            (resolved_protocol == "core_cpu_fp32_bs8" and actual_device == "cpu" and actual_dtype == "fp32" and bs == 8)
            or (resolved_protocol == "external_gpu_bf16_bs1" and actual_device == "cuda" and actual_dtype == "bf16" and bs == 1)
        )

    load_kw: Dict[str, Any] = {"trust_remote_code": False}
    if revision and not Path(model_id).exists():
        load_kw["revision"] = revision
    tok = tokenizer_loader(model_id, **load_kw)
    model = model_loader(model_id, **load_kw).eval()
    model = model.to(device=actual_device, dtype=actual_torch_dtype)

    texts = [build_baseline_text(r) for r in records]
    vecs: Optional[np.ndarray] = None
    from contextlib import nullcontext

    ctx = torch.inference_mode() if torch is not None else nullcontext()
    with ctx:
        for start in range(0, len(texts), bs):
            chunk = texts[start : start + bs]
            enc = tok(chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            if hasattr(enc, "to"):
                enc = enc.to(actual_device)
            else:
                enc = {k: (v.to(actual_device) if hasattr(v, "to") else v) for k, v in enc.items()}
            raw_cls = model(**enc).last_hidden_state[:, 0]
            if torch is not None and hasattr(raw_cls, "float"):
                x = torch.nn.functional.normalize(raw_cls.float(), dim=-1)
                x_np = x.cpu().numpy().astype(np.float32, copy=False)
            else:
                x_np = np.asarray(raw_cls, dtype=np.float32)
                norms = np.linalg.norm(x_np, axis=-1, keepdims=True)
                x_np = np.divide(x_np, np.where(norms == 0, 1.0, norms))
            if vecs is None:
                vecs = np.full((len(records), x_np.shape[-1]), np.nan, dtype=np.float32)
            vecs[start : start + len(chunk)] = x_np

    if vecs is None:
        vecs = np.empty((0, 1024), dtype=np.float32)
    if not np.all(np.isfinite(vecs)):
        raise ValueError("Non-finite BGE-M3 embeddings detected.")
    if len(vecs) > 0 and bool(np.any(np.all(vecs == 0, axis=-1))):
        raise ValueError("Invalid all-zero BGE-M3 embedding vector detected.")

    actual_protocol_label = resolved_protocol if not downgraded else f"{resolved_protocol}_downgraded_{actual_device}_{actual_dtype}"
    _atomic_savez_compressed(
        out_path,
        item_ids=np.array([r["id"] for r in records]),
        embeddings=vecs,
        research_mode=np.array(bool(research_mode)),
        manifest_verified=np.array(bool(manifest_verified)),
        protocol_verified=np.array(bool(actual_protocol_verified)),
        bge_protocol=np.array(actual_protocol_label),
        bge_revision=np.array(str(revision or "")),
        bge_device=np.array(actual_device),
        bge_dtype=np.array(actual_dtype),
        bge_batch_size=np.array(bs, dtype=np.int32),
    )
    print(
        f"[BGE-M3 | {actual_device}/{actual_dtype}/bs={bs} | proto={actual_protocol_label} | "
        f"rev={revision} | manifest_verified={manifest_verified} | protocol_verified={actual_protocol_verified}] "
        f"Saved {vecs.shape} -> {out_path}"
    )
    return {
        "device": actual_device,
        "dtype": actual_dtype,
        "batch_size": bs,
        "revision": str(revision or ""),
        "protocol": actual_protocol_label,
        "research_mode": bool(research_mode),
        "manifest_verified": bool(manifest_verified),
        "protocol_verified": bool(actual_protocol_verified),
    }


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
    sha_res = verify_model_config_sha256(
        model_ref=model_ref,
        expected_sha256=bb_cfg.get("config_sha256"),
        backbone_name=backbone_name,
        revision=bb_cfg.get("hub_revision"),
        strict=not (research_mode and skip_config_sha_check),
    )
    protocol_verified = (not research_mode) and bool(sha_res.get("verified", False))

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

    def run_forward(enc_dev: Dict[str, Any], output_hidden_states: bool) -> Any:
        with torch.inference_mode():
            return model(**enc_dev, use_cache=False, output_hidden_states=output_hidden_states)

    t0 = time.perf_counter()
    loop_out = run_llm_backbone_loop(
        records=records,
        backbone_name=backbone_name,
        layers=layers,
        h_dim=h_dim,
        np_dtype=np_dtype,
        th_dtype=th_dtype,
        max_input_tokens=max_input_tokens,
        mode=mode,
        prompts_cfg=prompts_cfg,
        format_chat_fn=format_chat,
        tokenize_fn=lambda text: tok(text, return_tensors="pt", add_special_tokens=False),
        forward_fn=run_forward,
        yes_id=yes_id,
        no_id=no_id,
        gen_fn=run_gen_call,
        score_validity_fn=score_binary_logit,
        enable_repair_retry=enable_repair_retry,
        to_device_fn=lambda d: {k: v.to("cuda") for k, v in d.items()},
        truncated_th_dtype=torch.float32,
    )

    save_dict: Dict[str, Any] = {
        "item_ids": np.array([r["id"] for r in records]),
        "direct_logits": loop_out["direct_logits"],
        "validity_logits": loop_out["validity_logits"],
        "layers": np.array(layers, dtype=np.int32),
        "mode": np.array(mode),
        "research_mode": np.array(bool(research_mode)),
        "manifest_verified": np.array(bool(manifest_verified)),
        "protocol_verified": np.array(bool(protocol_verified)),
    }
    if loop_out["ext_states"]:
        save_dict["ext_states"] = np.array(loop_out["ext_states"])
        save_dict["ext_subtypes"] = np.array(loop_out["ext_subtypes"])
    if loop_out["hidden_states"] is not None:
        save_dict["hidden_states"] = loop_out["hidden_states"]
        save_dict["hidden_states_valid"] = loop_out["hidden_states_valid"]
        save_dict["hidden_states_complete"] = np.array(True)

    out_file = out_dir / f"{safe_name(backbone_name)}_raw_outputs.npz"
    _atomic_savez_compressed(out_file, **save_dict)
    print(f"[{backbone_name}] Saved {len(records)} items (layers={layers}) in {time.perf_counter() - t0:.1f}s -> {out_file}")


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
    parser.add_argument("--research-mode", action="store_true", help="Explicit non-formal exploratory mode (disables strict public split manifest/protocol enforcement).")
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
        spec = resolve_bge_protocol_spec(
            args.bge_protocol,
            args.split,
            device=args.bge_device,
            dtype_name=args.bge_dtype,
            batch_size=args.bge_batch_size,
            research_mode=args.research_mode,
        )
        extract_bge_embeddings(
            records,
            args.model_path or models_cfg["encoder"]["model_id"],
            split_dir / "bge_m3_embeddings.npz",
            revision=models_cfg["encoder"].get("revision"),
            device=spec["device"],
            dtype_name=spec["dtype"],
            batch_size=spec["batch_size"],
            max_length=int(models_cfg["encoder"].get("max_length", 8192)),
            research_mode=args.research_mode,
            manifest_verified=(verified and not args.research_mode),
            protocol=spec["protocol"],
            protocol_verified=spec["protocol_verified"],
            split=args.split,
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
