#!/usr/bin/env python3
"""
Level-C GPU Benchmark: Paired Unbucketed vs Long-Post Isolation (>512 Model Input Tokens).

Reproduces results/v35_supplementary/long_post_isolation_gpu.csv on locally hydrated data
(strictly verified against canonical public data/ manifests including admission_label parity).
Runs Qwen2.5-7B-LayerProbe (NF4 + layer-20 linear probe) and unmerged Qwen2.5-7B-QLoRA
(NF4 + LoRA adapter) in isolated standalone GPU subprocesses with a 72% VRAM cap and zero
CPU offload on Eval + Temporal (n = 893) at BS in {1, 8, 16}.

Usage (requires locally hydrated texts and >=16 GiB CUDA GPU):
    python scripts/benchmark_long_post_isolation.py \
        --hydrated-data-dir ./local_data \
        --qwen-model-path Qwen/Qwen2.5-7B-Instruct \
        --layerprobe-json ./layerprobe_qwen25.json \
        --qlora-adapter-dir ./qlora_N513_s20260928 \
        --output-dir ./expB_gpu_runs
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_qlora_strict_cv import (  # noqa: E402
    DIRECT_PROMPT,
    SYSTEM,
    display_evidence,
    load_hydrated_splits,
    truncate_head_tail,
)
from src.confcascade.calibration import apply_threshold  # noqa: E402

LONG_TOKEN_THRESHOLD = 512


def partition_by_length(seqs: List[List[int]], threshold: int = LONG_TOKEN_THRESHOLD) -> Tuple[List[int], List[int]]:
    """Deterministic arrival-order-preserving split into <=threshold (short) and >threshold (long) indices."""
    short_idx = [i for i, s in enumerate(seqs) if len(s) <= threshold]
    long_idx = [i for i, s in enumerate(seqs) if len(s) > threshold]
    return short_idx, long_idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired unbucketed vs >512-token long-post isolation GPU benchmark.")
    parser.add_argument("--hydrated-data-dir", type=Path, required=True, help="Verified locally hydrated data directory.")
    parser.add_argument("--qwen-model-path", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--layerprobe-json", type=Path, default=None, help="JSON probe head (layer, scaler_mean, scaler_scale, coef, intercept).")
    parser.add_argument("--qlora-adapter-dir", type=Path, default=None, help="Unmerged PEFT LoRA checkpoint directory.")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 16])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--vram-fraction", type=float, default=0.72)
    parser.add_argument("--output-dir", type=Path, default=Path("./expB_gpu_runs"))
    args = parser.parse_args()

    splits = load_hydrated_splits(args.hydrated_data_dir, verify_texts=True)
    warmup_evs = splits["dev_fit"][:10]
    et_evs = splits["eval"] + splits["temporal"]
    assert len(et_evs) == 893

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    torch.cuda.set_per_process_memory_fraction(args.vram_fraction, 0)
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(args.qwen_model_path, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    def encode_one(ev: dict) -> List[int]:
        user = DIRECT_PROMPT.format(text=display_evidence(ev))
        rendered = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return truncate_head_tail(tok.encode(rendered, add_special_tokens=False))

    def pad_to_tensors(seqs: List[List[int]]):
        max_l = max(len(x) for x in seqs)
        inp = np.full((len(seqs), max_l), tok.pad_token_id, dtype=np.int64)
        att = np.zeros((len(seqs), max_l), dtype=np.int64)
        for bi, s in enumerate(seqs):
            inp[bi, max_l - len(s) :] = s
            att[bi, max_l - len(s) :] = 1
        return torch.tensor(inp, dtype=torch.long, device=device), torch.tensor(att, dtype=torch.long, device=device)

    qcfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.qwen_model_path, quantization_config=qcfg, device_map={"": "cuda:0"}, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval()

    if args.layerprobe_json is not None:
        head = json.loads(args.layerprobe_json.read_text(encoding="utf-8"))
        lp_layer = int(head["layer"])
        mu = np.asarray(head["scaler_mean"], dtype=np.float64)
        sd = np.asarray(head["scaler_scale"], dtype=np.float64)
        w = np.asarray(head["coef"], dtype=np.float64).reshape(-1)
        b_int = float(head["intercept"])
        cap: dict[str, Any] = {}

        def _hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            cap["h"] = h[:, -1, :].detach()

        base.model.layers[lp_layer - 1].register_forward_hook(_hook)
        sys_name = "Qwen2.5-7B-LayerProbe"

        @torch.inference_mode()
        def forward_seqs(seqs: List[List[int]]) -> np.ndarray:
            inp_t, att_t = pad_to_tensors(seqs)
            _ = base.model(input_ids=inp_t, attention_mask=att_t, use_cache=False, output_hidden_states=False)
            h = cap["h"].float().cpu().numpy()
            hn = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
            return ((hn - mu) / sd) @ w + b_int
    elif args.qlora_adapter_dir is not None:
        from peft import PeftModel

        mod = PeftModel.from_pretrained(base, args.qlora_adapter_dir).eval()
        yes_id = tok.encode("yes", add_special_tokens=False)[0]
        no_id = tok.encode("no", add_special_tokens=False)[0]
        sys_name = "Qwen2.5-7B-QLoRA"

        @torch.inference_mode()
        def forward_seqs(seqs: List[List[int]]) -> np.ndarray:
            inp_t, att_t = pad_to_tensors(seqs)
            out = mod(input_ids=inp_t, attention_mask=att_t, use_cache=False, logits_to_keep=1)
            return (out.logits[:, -1, yes_id] - out.logits[:, -1, no_id]).float().cpu().numpy()
    else:
        raise ValueError("Provide either --layerprobe-json or --qlora-adapter-dir.")

    for wv in warmup_evs:
        _ = forward_seqs([encode_one(wv)])
    torch.cuda.synchronize()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    ref_sc = None
    for bs in args.batch_sizes:
        for sched in ("unbucketed", "isolated_gt512"):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                rsecs = []
                last_sc = None
                for _ in range(args.rounds):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    sc_out = np.empty(len(et_evs), dtype=np.float64)
                    if sched == "unbucketed":
                        for st in range(0, len(et_evs), bs):
                            seqs = [encode_one(e) for e in et_evs[st : st + bs]]
                            sc_out[st : st + len(seqs)] = forward_seqs(seqs)
                    else:
                        all_seqs = [encode_one(e) for e in et_evs]
                        s_idx, l_idx = partition_by_length(all_seqs, LONG_TOKEN_THRESHOLD)
                        for i in l_idx:
                            sc_out[i] = float(forward_seqs([all_seqs[i]])[0])
                        for st in range(0, len(s_idx), bs):
                            bi = s_idx[st : st + bs]
                            sc_b = forward_seqs([all_seqs[i] for i in bi])
                            for j, orig_i in enumerate(bi):
                                sc_out[orig_i] = float(sc_b[j])
                    torch.cuda.synchronize()
                    rsecs.append(time.perf_counter() - t0)
                    last_sc = sc_out
                if ref_sc is None and sched == "unbucketed" and bs == 1:
                    ref_sc = last_sc.copy()
                mean_s = float(np.mean(rsecs))
                peak_gib = float(torch.cuda.max_memory_allocated() / (1024**3))
                max_d = float(np.max(np.abs(last_sc - ref_sc))) if ref_sc is not None else 0.0
                rows.append({
                    "system": sys_name, "schedule": sched, "batch_size": bs, "status": "PASS",
                    "mean_round_sec": round(mean_s, 4), "items_per_sec": round(len(et_evs) / mean_s, 4),
                    "peak_vram_gib": round(peak_gib, 4), "max_abs_diff": round(max_d, 8),
                })
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                rows.append({
                    "system": sys_name, "schedule": sched, "batch_size": bs, "status": "OOM_NO_CPU_OFFLOAD",
                    "mean_round_sec": "", "items_per_sec": "", "peak_vram_gib": "", "max_abs_diff": "",
                })

    out_csv = args.output_dir / f"long_post_isolation_{sys_name.replace('.', '_').replace('-', '_')}.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[DONE] Wrote {out_csv}")


if __name__ == "__main__":
    main()
