#!/usr/bin/env python3
"""GPU Inference Entrypoint (Path B): Frozen LLM Direct/Extraction logits, intermediate hidden states, and BGE-M3 embeddings.

Aligned with the formal experimental protocol:
  - Per-split subdirectory cache layout: <cache_dir>/<split>/bge_m3_embeddings.npz and <safe_bb>_raw_outputs.npz.
  - Exact BGE-M3 text+metadata concatenation (max_length=8192, CLS pooling, L2 normalized).
  - Exact Gemma3-12B loading via AutoModelForImageTextToText + AutoProcessor + gemma3_user_merge + native float32 hidden states.
  - Supports both --layer-mode selected (frozen single layer) and --layer-mode all (all 7 candidate layers for CV selection).
  - Preserves exact Extraction state semantics (VALID_SCORE / VALID_EMPTY / TECH_FAILURE; INVALID_SPANS never treated as VALID_EMPTY).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.baselines.prompts import (
    build_baseline_text,
    build_displayed_item,
    classify_extraction_state,
    deterministic_json_repair,
    parse_event_spans,
)


def safe_name(bb: str) -> str:
    return re.sub(r"[.-]", "_", bb)


def load_verified_jsonl(path: Path, allow_unverified: bool = False) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    missing = sum(1 for r in rows if not r.get("text"))
    if missing:
        raise RuntimeError(
            f"{missing}/{len(rows)} records in {path} have null/empty text. "
            "Run scripts/prepare_data.py first to hydrate or join local text."
        )
    if not allow_unverified:
        unver = sum(1 for r in rows if r.get("text_verified") is False)
        if unver:
            raise RuntimeError(
                f"{unver}/{len(rows)} records in {path} failed canonical text_sha256 verification. "
                "Pass --allow-unverified only for non-strict exploratory runs."
            )
    return rows


def extract_bge_embeddings(
    records: List[Dict],
    model_id: str,
    out_path: Path,
    device: str = "cuda",
    dtype_name: str = "bf16",
    max_length: int = 8192,
) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    use_device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).eval()
    if use_device == "cuda" and dtype_name == "bf16":
        model = model.to(device="cuda", dtype=torch.bfloat16)
    else:
        model = model.to(device=use_device, dtype=torch.float32)

    texts = [build_baseline_text(r) for r in records]
    vecs = np.zeros((len(records), 1024), dtype=np.float32)
    with torch.inference_mode():
        for i, t in enumerate(texts):
            enc = tok([t], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(use_device)
            x = model(**enc).last_hidden_state[:, 0].float()
            x = torch.nn.functional.normalize(x, dim=-1)
            vecs[i] = x[0].cpu().numpy()

    if not np.all(np.isfinite(vecs)):
        raise ValueError("Non-finite BGE-M3 embeddings detected.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, item_ids=np.array([r["id"] for r in records]), embeddings=vecs)
    print(f"[BGE-M3 | {use_device}/{dtype_name}] Saved {vecs.shape} -> {out_path}")


def run_llm_backbone(
    records: List[Dict],
    backbone_name: str,
    models_cfg: Dict,
    prompts_cfg: Dict,
    out_dir: Path,
    mode: str = "all",
    layer_mode: str = "all",
    enable_repair_retry: bool = False,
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
    qcfg = models_cfg["quantization"]
    bnb = BitsAndBytesConfig(
        load_in_4bit=bool(qcfg["load_in_4bit"]),
        bnb_4bit_quant_type=qcfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=bool(qcfg["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=getattr(torch, qcfg["bnb_4bit_compute_dtype"]),
    )

    if bb_cfg.get("model_class") == "AutoModelForImageTextToText":
        processor = AutoProcessor.from_pretrained(bb_cfg["model_id"], trust_remote_code=False)
        tok = processor.tokenizer
        model_cls = AutoModelForImageTextToText
    else:
        tok = AutoTokenizer.from_pretrained(bb_cfg["model_id"], trust_remote_code=False)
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
        bb_cfg["model_id"],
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

    def format_chat(system_msg: str, user_msg: str) -> str:
        if chat_mode == "gemma3_user_merge":
            msgs = [{"role": "user", "content": system_msg + "\n\n" + user_msg}]
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        msgs = [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]
        if chat_mode == "qwen3_no_think":
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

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
            if in_len > 4096:
                # Strict >4096 TECH_FAILURE for Direct; head-3584 + tail-512 truncation solely for LayerProbe
                if mode in ("all", "layerprobe") and hs_arr is not None:
                    ids = enc["input_ids"]
                    enc_lp = {
                        "input_ids": torch.cat([ids[:, :3584], ids[:, -512:]], dim=1).to("cuda"),
                    }
                    enc_lp["attention_mask"] = torch.ones_like(enc_lp["input_ids"])
                    with torch.inference_mode():
                        out = model(**enc_lp, use_cache=False, output_hidden_states=True)
                    for li, lnum in enumerate(layers):
                        vec = out.hidden_states[lnum][0, -1].to(torch.float32).cpu().numpy()
                        if not np.all(np.isfinite(vec)):
                            raise ValueError(f"Non-finite truncated hidden state at idx={idx}, layer={lnum} ({backbone_name})")
                        hs_arr[idx, li, :] = vec.astype(np_dtype)
            else:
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

        if mode in ("all", "extraction"):
            body = rec["text"]
            ext_rendered = format_chat(prompts_cfg["system_extraction"], prompts_cfg["extraction_candidate_prompt"].format(body=body))
            e_enc = tok(ext_rendered, return_tensors="pt", add_special_tokens=False)
            if int(e_enc["input_ids"].shape[-1]) > 4096:
                ext_states.append("TECH_FAILURE")
                ext_subtypes.append("MODEL_ERROR")
            else:
                e_dev = {k: v.to("cuda") for k, v in e_enc.items()}
                with torch.inference_mode():
                    gen = model.generate(**e_dev, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
                raw_out = tok.decode(gen[0, e_enc["input_ids"].shape[-1] :], skip_special_tokens=True)
                spans, gen_status, _ = parse_event_spans(raw_out, body)
                if enable_repair_retry and gen_status in ("INVALID_JSON", "INVALID_SCHEMA", "INVALID_SPANS") and not spans:
                    spans, gen_status, _ = deterministic_json_repair(raw_out, body)
                if enable_repair_retry and gen_status in ("INVALID_JSON", "INVALID_SCHEMA", "INVALID_SPANS") and not spans:
                    retry_user = prompts_cfg["extraction_candidate_prompt"].format(body=body) + prompts_cfg["extraction_retry_suffix"]
                    r_enc = tok(format_chat(prompts_cfg["system_extraction"], retry_user), return_tensors="pt", add_special_tokens=False)
                    if int(r_enc["input_ids"].shape[-1]) <= 4096:
                        with torch.inference_mode():
                            r_gen = model.generate(**{k: v.to("cuda") for k, v in r_enc.items()}, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
                        r_raw = tok.decode(r_gen[0, r_enc["input_ids"].shape[-1] :], skip_special_tokens=True)
                        spans, gen_status, _ = deterministic_json_repair(r_raw, body)

                val_logits: List[float] = []
                for sp in spans:
                    at = body.index(sp)
                    marked = body[:at] + "<target>" + sp + "</target>" + body[at + len(sp) :]
                    v_disp = build_displayed_item(dict(rec, text=marked))
                    v_rendered = format_chat(prompts_cfg["system_binary"], prompts_cfg["extraction_validity_prompt"].format(text=v_disp))
                    v_enc = tok(v_rendered, return_tensors="pt", add_special_tokens=False)
                    if int(v_enc["input_ids"].shape[-1]) <= 4096:
                        with torch.inference_mode():
                            v_out = model(**{k: v.to("cuda") for k, v in v_enc.items()}, use_cache=False)
                        v_log = v_out.logits[0, -1].float()
                        vl = float((v_log[yes_id] - v_log[no_id]).cpu())
                        if math.isfinite(vl):
                            val_logits.append(vl)

                state, subtype = classify_extraction_state(spans, gen_status, val_logits)
                if state == "VALID_SCORE":
                    validity_logits[idx] = max(val_logits)
                ext_states.append(state)
                ext_subtypes.append(subtype)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_dict = {
        "item_ids": np.array([r["id"] for r in records]),
        "direct_logits": direct_logits,
        "validity_logits": validity_logits,
        "layers": np.array(layers, dtype=np.int32),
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
    parser = argparse.ArgumentParser(description="Run frozen GPU inference into per-split cache subdirectories.")
    parser.add_argument("--input-jsonl", type=Path, required=True, help="Reconstructed JSONL with verified non-null text.")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Root cache directory (outputs written under <cache-dir>/<split>/).")
    parser.add_argument("--split", type=str, required=True, choices=["dev_fit", "dev_cal", "eval", "temporal", "crisislext26", "rumoureval_reddit"])
    parser.add_argument("--backbone", type=str, default="Qwen2.5-7B", help="Backbone name from configs/models.json or 'BGE-M3'.")
    parser.add_argument("--mode", choices=["all", "direct", "extraction", "layerprobe"], default="all")
    parser.add_argument("--layer-mode", choices=["selected", "all"], default="all", help="'all' extracts 7 candidate layers for CV; 'selected' extracts only frozen best_layer.")
    parser.add_argument("--bge-device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--bge-dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--allow-unverified", action="store_true", help="Allow research-mode records with text_verified=False.")
    args = parser.parse_args()

    models_cfg = json.loads((REPO_ROOT / "configs/models.json").read_text(encoding="utf-8"))
    prompts_cfg = json.loads((REPO_ROOT / "configs/prompts.json").read_text(encoding="utf-8"))
    records = load_verified_jsonl(args.input_jsonl, allow_unverified=args.allow_unverified)
    split_dir = args.cache_dir / args.split

    if args.backbone == "BGE-M3":
        extract_bge_embeddings(
            records,
            models_cfg["encoder"]["model_id"],
            split_dir / "bge_m3_embeddings.npz",
            device=args.bge_device,
            dtype_name=args.bge_dtype,
            max_length=int(models_cfg["encoder"].get("max_length", 8192)),
        )
    else:
        if args.backbone not in models_cfg["backbones"]:
            raise ValueError(f"Unknown backbone '{args.backbone}'. Choose from: {list(models_cfg['backbones'].keys())}")
        run_llm_backbone(records, args.backbone, models_cfg, prompts_cfg, split_dir, mode=args.mode, layer_mode=args.layer_mode)


if __name__ == "__main__":
    main()
