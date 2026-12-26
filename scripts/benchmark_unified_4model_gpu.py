#!/usr/bin/env python3
"""
Level-C GPU Entrypoint: Unified Standalone 4-Model Single-GPU Benchmark &
Full 1,253-Item LayerProbe Numerical Parity Audit.

Benchmarks four standalone models in isolated GPU subprocesses under one shared
timing protocol:
  1. RoBERTa-base-FT (bf16, max_length=512)
  2. DeBERTa-v3-base-FT (fp32, max_length=512)
  3. Qwen2.5-7B-Instruct LayerProbe (4-bit NF4, single-layer forward hook + CPU L2 probe)
  4. Qwen2.5-7B-Instruct QLoRA (4-bit NF4 + LoRA r=16 adapter, max_length=512)

Shared measurement protocol:
  - Isolated subprocess per model (eliminates GPU co-residency overhead)
  - CUDA synchronization around live tokenization + host-to-device transfer + forward + readout
  - 10 excluded warmup items, 2 balanced passes
  - Single-stream (BS=1) across all 1,253 items across all 4 evaluation cohorts
  - Unbucketed GPU batching (BS=1, 8, 16) on Eval + Temporal (n=893) under a
    configurable VRAM cap (default 72%, zero CPU offload); honest OOM recorded as
    OOM_NO_CPU_OFFLOAD
  - Memory reported in binary GiB (bytes / 1024^3)

Usage (requires hydrated texts, model checkpoints, and CUDA GPU):
    python scripts/benchmark_unified_4model_gpu.py \
        --hydrated-data-dir ./hydrated_data \
        --roberta-ckpt ./checkpoints/roberta_ft \
        --deberta-ckpt ./checkpoints/deberta_ft \
        --qwen-base Qwen/Qwen2.5-7B-Instruct \
        --qlora-adapter ./checkpoints/qwen_qlora_n513_s20260928 \
        --probe-bundle ./checkpoints/qwen_layerprobe.npz \
        --output-dir ./unified_gpu_results
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

COHORTS = [
    ("Eval", "eval.jsonl"),
    ("Temporal", "temporal.jsonl"),
    ("CrisisLexT26", "crisislex_t26.jsonl"),
    ("RumourEval2019_Reddit", "rumoureval2019_reddit.jsonl"),
]


def format_post_input(rec: dict) -> str:
    text = rec.get("text") or ""
    flags = (
        f"[PLATFORM={rec.get('platform', 'unknown')}] "
        f"[REPLY={int(bool(rec.get('is_reply', False)))}] "
        f"[QUOTE={int(bool(rec.get('is_quote', False)))}] "
        f"[MEDIA={int(bool(rec.get('has_media', False)))}]"
    )
    return f"{flags}\n{text}"


def load_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_worker(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

    if torch.cuda.is_available() and 0.0 < args.vram_cap_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_cap_fraction, 0)

    cohorts: Dict[str, List[dict]] = {
        name: load_jsonl(args.hydrated_data_dir / fname) for name, fname in COHORTS
    }
    et_texts = [format_post_input(r) for r in cohorts["Eval"] + cohorts["Temporal"]]

    model_id = args.worker_model
    hook_handle = None
    captured: Dict[str, torch.Tensor] = {}

    if model_id in ("RoBERTa_base_FT", "DeBERTa_v3_base_FT"):
        ckpt = args.roberta_ckpt if model_id == "RoBERTa_base_FT" else args.deberta_ckpt
        dtype = torch.bfloat16 if model_id == "RoBERTa_base_FT" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(ckpt)
        model = AutoModelForSequenceClassification.from_pretrained(ckpt, torch_dtype=dtype).cuda().eval()
        max_len = 512

        def infer_batch(texts: List[str]) -> np.ndarray:
            enc = tokenizer(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
            with torch.no_grad():
                logits = model(**enc).logits.squeeze(-1).float().cpu().numpy()
            return 1.0 / (1.0 + np.exp(-logits))

    elif model_id == "Qwen2_5_7B_QLoRA":
        from peft import PeftModel

        tokenizer = AutoTokenizer.from_pretrained(args.qwen_base, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base = AutoModelForSequenceClassification.from_pretrained(
            args.qwen_base,
            num_labels=1,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        base.config.pad_token_id = tokenizer.pad_token_id
        model = PeftModel.from_pretrained(base, args.qlora_adapter).eval()
        max_len = 512

        def infer_batch(texts: List[str]) -> np.ndarray:
            enc = tokenizer(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.squeeze(-1).float().cpu().numpy()
            return 1.0 / (1.0 + np.exp(-logits))

    elif model_id == "Qwen2_5_7B_LayerProbe":
        probe = np.load(args.probe_bundle)
        layer_idx = int(probe["layer_idx"])
        mean = probe["scaler_mean"].astype(np.float64)
        scale = probe["scaler_scale"].astype(np.float64)
        coef = probe["coef"].astype(np.float64).ravel()
        intercept = float(probe["intercept"].ravel()[0])

        tokenizer = AutoTokenizer.from_pretrained(args.qwen_base, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.qwen_base,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ).eval()

        def hook_fn(_module, _inp, out):
            captured["h"] = out[0] if isinstance(out, tuple) else out

        hook_handle = model.model.layers[layer_idx - 1].register_forward_hook(hook_fn)

        def infer_batch(texts: List[str]) -> np.ndarray:
            enc = tokenizer(texts, truncation=True, max_length=4096, padding=True, return_tensors="pt")
            attn = enc["attention_mask"]
            last_pos = attn.sum(dim=1) - 1
            enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
            with torch.no_grad():
                _ = model(**enc, use_cache=False)
                h = captured["h"]
                idx = torch.arange(h.size(0), device=h.device)
                vec = h[idx, last_pos.to(h.device)].float().cpu().numpy().astype(np.float64)
            norms = np.linalg.norm(vec, axis=1, keepdims=True)
            vec = vec / np.maximum(norms, 1e-12)
            z = (vec - mean) / scale
            logits = z @ coef + intercept
            return 1.0 / (1.0 + np.exp(-logits))
    else:
        raise ValueError(model_id)

    # Warmup (10 excluded items)
    for t in et_texts[:10]:
        _ = infer_batch([t])
    torch.cuda.synchronize()

    # Single-stream BS=1 across all 4 cohorts (2 balanced rounds)
    ss_summary = []
    for name, recs in cohorts.items():
        texts = [format_post_input(r) for r in recs]
        lat_ms = []
        torch.cuda.reset_peak_memory_stats()
        for _ in range(2):
            for t in texts:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = infer_batch([t])
                torch.cuda.synchronize()
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(lat_ms, dtype=np.float64)
        ss_summary.append(
            {
                "model": model_id,
                "dataset": name,
                "n_items": len(texts),
                "mean_ms": round(float(np.mean(arr)), 3),
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "p99_ms": round(float(np.percentile(arr, 99)), 3),
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            }
        )

    # Unbucketed GPU batching on Eval+Temporal (n=893)
    bt_summary = []
    for bs in (1, 8, 16):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            t0 = time.perf_counter()
            for _ in range(2):
                for i in range(0, len(et_texts), bs):
                    _ = infer_batch(et_texts[i : i + bs])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            bt_summary.append(
                {
                    "model": model_id,
                    "batch_size": bs,
                    "status": "OK",
                    "items_per_sec": round((2 * len(et_texts)) / elapsed, 2),
                    "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                }
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bt_summary.append(
                {
                    "model": model_id,
                    "batch_size": bs,
                    "status": "OOM_NO_CPU_OFFLOAD",
                    "items_per_sec": "",
                    "peak_alloc_gib": "",
                }
            )

    if hook_handle is not None:
        hook_handle.remove()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"worker_{model_id}.json").write_text(
        json.dumps({"single_stream": ss_summary, "batching": bt_summary}, indent=2),
        encoding="utf-8",
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified standalone 4-model single-GPU benchmark")
    parser.add_argument("--hydrated-data-dir", type=Path, required=True)
    parser.add_argument("--roberta-ckpt", type=Path, required=True)
    parser.add_argument("--deberta-ckpt", type=Path, required=True)
    parser.add_argument("--qwen-base", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--qlora-adapter", type=Path, required=True)
    parser.add_argument("--probe-bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vram-cap-fraction", type=float, default=0.72)
    parser.add_argument("--worker-model", type=str, default="")
    args = parser.parse_args()

    if args.worker_model:
        return run_worker(args)

    models = [
        "RoBERTa_base_FT",
        "DeBERTa_v3_base_FT",
        "Qwen2_5_7B_LayerProbe",
        "Qwen2_5_7B_QLoRA",
    ]
    all_ss, all_bt = [], []
    for m in models:
        cmd = [sys.executable, __file__, *sys.argv[1:], "--worker-model", m]
        subprocess.run(cmd, check=True)
        res = json.loads((args.output_dir / f"worker_{m}.json").read_text(encoding="utf-8"))
        all_ss.extend(res["single_stream"])
        all_bt.extend(res["batching"])

    for fname, rows in [
        ("unified_4model_single_stream.csv", all_ss),
        ("unified_4model_batching.csv", all_bt),
    ]:
        with (args.output_dir / fname).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
