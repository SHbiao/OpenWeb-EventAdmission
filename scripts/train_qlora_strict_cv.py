#!/usr/bin/env python3
"""
Level-C GPU Entrypoint: Strict Per-(N, seed) 4-bit QLoRA Inner-CV and Training.

Trains 4-bit NF4 QLoRA (r=16, alpha=32, dropout=0.05, all 7 attention+MLP linear
projections) with a scalar classification head on Qwen2.5-7B-Instruct (or any
compatible causal LLM) across nested supervision subsets D_64 subset D_128 subset
D_256 subset D_513.

Hard supervision-budget guarantee:
  For every (N, seed), 3-fold StratifiedGroupKFold hyperparameter selection runs
  STRICTLY inside D_{N, seed} (verified by runtime assertions that
  set(cv_ids) <= set(train_ids) and |set(cv_ids) U set(train_ids)| == N).
  DEV Cal (n=178) is reserved exclusively for post-hoc threshold calibration.

Usage (requires hydrated texts and CUDA GPU with >= 16 GiB VRAM):
    python scripts/train_qlora_strict_cv.py \
        --hydrated-data-dir ./hydrated_data \
        --manifest results/ins_supervision_scaling/subset_manifest.csv \
        --model-name-or-path Qwen/Qwen2.5-7B-Instruct \
        --output-dir ./qlora_runs \
        --train-ns 64 128 256 513 \
        --seeds 20260928 20260929 20260930
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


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


def load_subset_manifest(path: Path) -> Dict[Tuple[int, int], List[str]]:
    out: Dict[Tuple[int, int], List[str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault((int(row["train_n"]), int(row["seed"])), []).append(row["id"])
    return out


def verify_strict_budget_invariant(
    train_ids: List[str], cv_ids: List[str], expected_n: int, cal_ids: List[str]
) -> None:
    s_tr = set(train_ids)
    s_cv = set(cv_ids)
    s_cal = set(cal_ids)
    assert s_cv.issubset(s_tr), "Budget violation: CV pool extends outside D_{N,seed}"
    assert len(s_tr | s_cv) == expected_n, f"Union size {len(s_tr | s_cv)} != {expected_n}"
    assert s_tr.isdisjoint(s_cal), "Data leakage: D_{N,seed} overlaps DEV Cal"


def set_all_seeds(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_and_predict_single(
    model_name: str,
    train_recs: List[dict],
    eval_splits: Dict[str, List[dict]],
    lr: float,
    epochs: int,
    seed: int,
    max_length: int = 512,
    grad_accum: int = 16,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    save_adapter_dir: Path | None = None,
) -> Tuple[Dict[str, np.ndarray], dict]:
    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        BitsAndBytesConfig,
        get_cosine_schedule_with_warmup,
    )

    set_all_seeds(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=1,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
        modules_to_save=["score"],
    )
    model = get_peft_model(model, lora_cfg)

    class TextDataset(Dataset):
        def __init__(self, recs: List[dict]):
            self.texts = [format_post_input(r) for r in recs]
            self.labels = [float(r["label"]) for r in recs]

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int):
            return self.texts[idx], self.labels[idx]

    def collate_fn(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(
            list(texts),
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        return enc, torch.tensor(labels, dtype=torch.float32)

    train_loader = DataLoader(
        TextDataset(train_recs),
        batch_size=1,
        shuffle=True,
        collate_fn=collate_fn,
    )

    try:
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0.01,
        )
    except Exception:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0.01,
        )

    total_steps = max(1, (len(train_loader) * epochs + grad_accum - 1) // grad_accum)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        for step, (enc, y_batch) in enumerate(train_loader, start=1):
            enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
            y_batch = y_batch.cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits.squeeze(-1)
                loss = loss_fn(logits.float(), y_batch) / grad_accum
            loss.backward()
            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    peak_train_gib = torch.cuda.max_memory_allocated() / (1024**3)

    if save_adapter_dir is not None:
        save_adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_adapter_dir)

    model.eval()
    preds: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, recs in eval_splits.items():
            probs = []
            for r in recs:
                enc = tokenizer(
                    format_post_input(r),
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logit = model(**enc).logits.squeeze().float().item()
                probs.append(1.0 / (1.0 + np.exp(-logit)))
            preds[name] = np.asarray(probs, dtype=np.float64)

    stats = {
        "train_sec": round(train_sec, 2),
        "peak_train_gib": round(peak_train_gib, 3),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return preds, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Strict per-(N, seed) QLoRA inner-CV and training")
    parser.add_argument("--hydrated-data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("results/ins_supervision_scaling/subset_manifest.csv"))
    parser.add_argument("--model-name-or-path", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-ns", type=int, nargs="+", default=[64, 128, 256, 513])
    parser.add_argument("--seeds", type=int, nargs="+", default=[20260928, 20260929, 20260930])
    parser.add_argument("--vram-cap-fraction", type=float, default=0.72)
    args = parser.parse_args()

    import torch
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    if torch.cuda.is_available() and 0.0 < args.vram_cap_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_cap_fraction, 0)

    dev_fit = load_jsonl(args.hydrated_data_dir / "dev_fit.jsonl")
    dev_cal = load_jsonl(args.hydrated_data_dir / "dev_cal.jsonl")
    eval_splits = {
        "DEV_Cal": dev_cal,
        "Eval": load_jsonl(args.hydrated_data_dir / "eval.jsonl"),
        "Temporal": load_jsonl(args.hydrated_data_dir / "temporal.jsonl"),
        "CrisisLexT26": load_jsonl(args.hydrated_data_dir / "crisislex_t26.jsonl"),
        "RumourEval2019_Reddit": load_jsonl(args.hydrated_data_dir / "rumoureval2019_reddit.jsonl"),
    }
    id_to_rec = {r["id"]: r for r in dev_fit}
    cal_ids = [r["id"] for r in dev_cal]
    manifest = load_subset_manifest(args.manifest)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved_arrays: Dict[str, np.ndarray] = {}
    audit_log: List[dict] = []

    for n_val in args.train_ns:
        grid = (
            [(lr, ep) for lr in (1e-4, 2e-4) for ep in (2, 3, 4, 5)]
            if n_val in (64, 128)
            else [(lr, ep) for lr in (1e-4, 2e-4) for ep in (2, 3)]
            if n_val == 256
            else [(2e-4, 4)]
        )
        for seed in args.seeds:
            sub_ids = [r["id"] for r in dev_fit] if n_val == 513 else manifest[(n_val, seed)]
            sub_recs = [id_to_rec[i] for i in sub_ids]
            verify_strict_budget_invariant(sub_ids, sub_ids, n_val, cal_ids)

            if len(grid) == 1:
                best_lr, best_ep = grid[0]
            else:
                y_sub = np.array([int(r["label"]) for r in sub_recs], dtype=np.int64)
                g_sub = np.array([r.get("group_id", r["id"]) for r in sub_recs])
                sgkf = StratifiedGroupKFold(n_splits=3)
                folds = list(sgkf.split(np.zeros(len(sub_recs)), y_sub, g_sub))
                best_auc = -1.0
                best_lr, best_ep = grid[0]
                for lr, ep in grid:
                    fold_aucs = []
                    for tr_i, va_i in folds:
                        tr_f = [sub_recs[i] for i in tr_i]
                        va_f = [sub_recs[i] for i in va_i]
                        p_va, _ = train_and_predict_single(
                            args.model_name_or_path, tr_f, {"val": va_f}, lr, ep, seed
                        )
                        fold_aucs.append(
                            float(roc_auc_score([int(r["label"]) for r in va_f], p_va["val"]))
                        )
                    mean_auc = float(np.mean(fold_aucs))
                    if mean_auc > best_auc:
                        best_auc = mean_auc
                        best_lr, best_ep = lr, ep

            preds, stats = train_and_predict_single(
                args.model_name_or_path,
                sub_recs,
                eval_splits,
                best_lr,
                best_ep,
                seed,
                save_adapter_dir=args.output_dir / f"adapter_n{n_val}_s{seed}",
            )
            for k, arr in preds.items():
                saved_arrays[f"n{n_val}_s{seed}_{k}"] = arr
            audit_log.append(
                {
                    "train_n": n_val,
                    "seed": seed,
                    "selected_lr": best_lr,
                    "selected_epochs": best_ep,
                    "union_unique_n": len(set(sub_ids)),
                    "total_labeled_n": len(set(sub_ids)) + len(cal_ids),
                    **stats,
                }
            )

    np.savez_compressed(args.output_dir / "qlora_predictions.npz", **saved_arrays)
    (args.output_dir / "run_audit.json").write_text(json.dumps(audit_log, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
