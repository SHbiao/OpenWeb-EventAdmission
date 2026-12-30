#!/usr/bin/env python3
"""Public fine-tuning and calibration script for compact supervised encoders.

Supports two transparently separated N=513 training protocols (never conflated):
  1. ``--protocol full_data_reference`` (default):
     5-fold ``StratifiedGroupKFold`` hyperparameter selection on ``DEV Fit``
     (n=513) over ``lr in {1e-5, 2e-5, 3e-5}`` x ``epochs in {2, 3, 5}``,
     ``is_reply=1/0`` text formatting, ``micro_batch_size=4, grad_accum=4``,
     retraining full ``DEV Fit`` across seeds ``20260928, 20260929, 20260930``.
  2. ``--protocol matched_scaling``:
     Exact N=513 training configuration used to produce the matched-scaling
     checkpoints timed in the unified 4-model GPU benchmark
     (``results/qlora_study/unified_4model_*.csv``): ``is_reply_True/False``
     baseline text formatting, fixed ``lr=3e-5, epochs=5`` at N=513, uniform
     AdamW ``weight_decay=0.01``, ``micro_batch_size=8, grad_accum=2`` for
     ``RoBERTa-base-FT`` (``bfloat16``) and ``micro_batch_size=4, grad_accum=4``
     for ``DeBERTa-v3-base-FT`` (``float32``), linear warmup-decay (10% warmup),
     and global 512-token padding across ``DEV Fit``.

In both protocols:
  - Local hydrated JSONL splits are strictly verified against public dehydrated
    ``data/`` manifests (IDs, order, non-empty text, canonical SHA-256,
    structural metadata) unless ``--research-mode`` is explicitly supplied.
  - ``--save-checkpoints-dir`` saves each seed's final ``DEV Fit`` model weights,
    tokenizer, and ``checkpoint_metadata.json`` (never inner-CV fold models)
    under protocol-distinct directory names so weights from the two protocols
    are never conflated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re
import sys
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.confcascade.calibration import max_fp_clopper_pearson

DEFAULT_SEEDS = [20260928, 20260929, 20260930]
LR_GRID = [1e-5, 2e-5, 3e-5]
EPOCH_GRID = [2, 3, 5]
MATCHED_SCALING_N513_HP = (3e-5, 5)


def canonical_text_sha256(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip()).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def format_encoder_input(
    text: str,
    is_reply: bool,
    is_quote: bool,
    has_media: bool,
    *,
    protocol: str = "full_data_reference",
) -> str:
    """Format encoder text + structural flags matching the selected training protocol."""
    if protocol == "matched_scaling":
        return (
            f"{text or ''}\n"
            f"is_reply_{bool(is_reply)} is_quote_{bool(is_quote)} has_media_{bool(has_media)}"
        )
    if protocol == "full_data_reference":
        return (
            f"{(text or '').strip()}\n"
            f"is_reply={int(bool(is_reply))} is_quote={int(bool(is_quote))} has_media={int(bool(has_media))}"
        )
    raise ValueError(f"Unknown training protocol: {protocol!r}")


def batch_schedule_for_protocol(model_name: str, protocol: str) -> tuple[int, int]:
    """Return (micro_batch_size, grad_accum) matching the selected protocol (effective batch size = 16)."""
    if protocol == "matched_scaling" and model_name == "RoBERTa-base-FT":
        return (8, 2)
    return (4, 4)


def select_cal_threshold(y_cal: np.ndarray, scores_cal: np.ndarray, k_max: int) -> dict[str, Any]:
    """Exact DEV Cal operating-point threshold search matching core calibration."""
    y_cal = np.asarray(y_cal, dtype=int)
    scores_cal = np.asarray(scores_cal, dtype=np.float64)
    uniq = np.sort(np.unique(scores_cal))
    if len(uniq) == 0:
        raise ValueError("Empty calibration score array.")
    mids = (uniq[:-1] + uniq[1:]) / 2.0
    cands = np.concatenate(([uniq[0] - 1.0], mids, [uniq[-1] + 1.0]))

    best: tuple[int, int, float, float] | None = None
    best_tp, best_fp, best_thr = -1, 10**9, float(cands[-1])
    for thr in cands:
        pred = (scores_cal >= thr).astype(int)
        fp = int(np.sum((pred == 1) & (y_cal == 0)))
        if fp > k_max:
            continue
        tp = int(np.sum((pred == 1) & (y_cal == 1)))
        key = (tp, -fp, float(thr))
        if best is None or key > best:
            best = key
            best_tp, best_fp, best_thr = tp, fp, float(thr)

    n_pos = int(np.sum(y_cal == 1))
    n_neg = int(np.sum(y_cal == 0))
    return {
        "threshold": best_thr,
        "cal_TP": best_tp,
        "cal_FP": best_fp,
        "cal_FPR": best_fp / n_neg if n_neg > 0 else 0.0,
        "cal_Retention": best_tp / n_pos if n_pos > 0 else 0.0,
    }


def load_verified_jsonl(jsonl_path: pathlib.Path, manifest_jsonl: pathlib.Path | None, research_mode: bool) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if research_mode:
        return rows
    if manifest_jsonl is None or not manifest_jsonl.exists():
        raise FileNotFoundError(f"Canonical manifest required unless --research-mode is set: {manifest_jsonl}")
    ref = [json.loads(line) for line in manifest_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != len(ref):
        raise ValueError(f"Length mismatch for {jsonl_path}: {len(rows)} vs {len(ref)}")
    for idx, (rec, m) in enumerate(zip(rows, ref)):
        rec_id = str(rec.get("id", rec.get("item_id")))
        if rec_id != str(m["id"]):
            raise ValueError(f"ID mismatch at row {idx}: {rec_id} vs {m['id']}")
        if "admission_label" in m:
            lbl = rec.get("admission_label")
            if isinstance(lbl, bool) or not isinstance(lbl, int) or lbl != int(m["admission_label"]):
                raise ValueError(
                    f"admission_label mismatch at {rec_id}: got {lbl!r}, expected {int(m['admission_label'])}"
                )
        raw_text = rec.get("text")
        if not isinstance(raw_text, str) or not raw_text:
            raise ValueError(f"Missing or empty text at {rec_id} in {jsonl_path}")
        got_sha = canonical_text_sha256(raw_text)
        if got_sha != m["text_sha256"]:
            raise ValueError(f"Canonical text SHA-256 mismatch at {rec_id}")
        if "published_utc" in m and str(rec.get("published_utc", "")) != str(m["published_utc"]):
            raise ValueError(f"Structural metadata mismatch on published_utc at {rec_id}")
        for flag in ("is_reply", "is_quote", "has_media"):
            if flag in m and bool(rec.get(flag, False)) != bool(m[flag]):
                raise ValueError(f"Structural metadata mismatch on {flag} at {rec_id}")
    return rows


def set_all_seeds(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def checkpoint_dir_for_seed(
    base_dir: pathlib.Path,
    model_name: str,
    seed: int,
    *,
    protocol: str = "full_data_reference",
) -> pathlib.Path:
    """Return deterministic, protocol-tagged per-seed checkpoint directory for final DEV Fit runs."""
    safe_model = re.sub(r"[^A-Za-z0-9]+", "_", model_name).strip("_")
    tag = "matched_scaling" if protocol == "matched_scaling" else "fullref"
    return base_dir / f"{safe_model}_{tag}_N513_s{int(seed)}"


def save_encoder_checkpoint(
    model: Any,
    tokenizer: Any,
    ckpt_dir: pathlib.Path,
    metadata: dict[str, Any],
) -> pathlib.Path:
    """Save final per-seed fine-tuned encoder weights, tokenizer, and protocol metadata."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    (ckpt_dir / "checkpoint_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return ckpt_dir


def train_and_score_split(
    model_id: str,
    revision: str,
    precision: str,
    train_texts: list[str],
    train_y: np.ndarray,
    eval_splits: dict[str, list[str]],
    lr: float,
    epochs: int,
    seed: int,
    max_length: int = 512,
    micro_batch_size: int = 4,
    grad_accum: int = 4,
    save_checkpoint_dir: pathlib.Path | None = None,
    checkpoint_metadata: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=False)
    use_bf16 = precision == "bfloat16" and device.type == "cuda"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        revision=revision,
        num_labels=2,
        dtype=torch.float32,
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)

    enc_train = tokenizer(train_texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
    n = len(train_texts)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = max(1, (n + micro_batch_size * grad_accum - 1) // (micro_batch_size * grad_accum))
    total_steps = steps_per_epoch * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(round(0.10 * total_steps)), total_steps)
    loss_fn = torch.nn.CrossEntropyLoss()

    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(n)
        optimizer.zero_grad(set_to_none=True)
        for step_idx, start in enumerate(range(0, n, micro_batch_size)):
            idx = order[start : start + micro_batch_size]
            batch = {k: v[idx].to(device) for k, v in enc_train.items()}
            labels = torch.tensor(train_y[idx], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(**batch).logits
                loss = loss_fn(logits, labels) / grad_accum
            loss.backward()
            if (step_idx + 1) % grad_accum == 0 or (start + micro_batch_size) >= n:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

    model.eval()
    outputs: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for split_name, texts in eval_splits.items():
            scores: list[float] = []
            for start in range(0, len(texts), 8):
                enc = tokenizer(
                    texts[start : start + 8],
                    truncation=True,
                    max_length=max_length,
                    padding=True,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(**enc).logits
                diff = (logits[:, 1] - logits[:, 0]).float().cpu().numpy()
                scores.extend(diff.tolist())
            outputs[split_name] = np.asarray(scores, dtype=np.float64)
    if save_checkpoint_dir is not None:
        meta = dict(checkpoint_metadata or {})
        proto_tag = str(meta.get("training_protocol", "full_data_reference_5fold_cv"))
        meta.setdefault("training_protocol", proto_tag)
        meta.setdefault("repo_id", model_id)
        meta.setdefault("pinned_revision", revision)
        meta.setdefault("precision", precision)
        meta.setdefault("lr", float(lr))
        meta.setdefault("epochs", int(epochs))
        meta.setdefault("seed", int(seed))
        meta.setdefault("max_length", int(max_length))
        meta.setdefault("micro_batch_size", int(micro_batch_size))
        meta.setdefault("grad_accum", int(grad_accum))
        if proto_tag == "matched_scaling_n513":
            meta.setdefault("text_format", "is_reply_True/False")
            meta.setdefault(
                "benchmark_checkpoint_note",
                "Matched-scaling N=513 checkpoint matching the protocol timed in "
                "results/qlora_study/unified_4model_*.csv (distinct from full_data_reference_5fold_cv).",
            )
        else:
            meta.setdefault("text_format", "is_reply=1/0")
            meta.setdefault(
                "benchmark_checkpoint_note",
                "Full-data N=513 5-fold CV reference checkpoint. Architecture matches the matched-scaling "
                "N=513 seed 20260928 checkpoints timed in results/qlora_study/unified_4model_*.csv, but "
                "learned weights from the two protocols are distinct and non-interchangeable for accuracy.",
            )
        save_encoder_checkpoint(model, tokenizer, save_checkpoint_dir, meta)

    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune and calibrate compact supervised admission encoder.")
    parser.add_argument("--model", choices=["DeBERTa-v3-base-FT", "RoBERTa-base-FT"], required=True)
    parser.add_argument("--data-dir", type=pathlib.Path, required=True, help="Local hydrated JSONL directory.")
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--protocol",
        choices=["full_data_reference", "matched_scaling"],
        default="full_data_reference",
        help=(
            "'full_data_reference' runs 5-fold CV with is_reply=1/0 formatting; "
            "'matched_scaling' reproduces the N=513 matched-scaling checkpoints timed in "
            "scripts/benchmark_unified_4model_gpu.py (lr=3e-5, epochs=5, is_reply_True/False)."
        ),
    )
    parser.add_argument(
        "--save-checkpoints-dir",
        type=pathlib.Path,
        default=None,
        help="Optional root directory to save per-seed final DEV Fit model weights and tokenizer (not CV folds).",
    )
    parser.add_argument("--config", type=pathlib.Path, default=REPO_ROOT / "configs" / "supervised_encoder_config.json")
    parser.add_argument("--research-mode", action="store_true", help="Skip canonical public manifest verification.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))[args.model]
    split_specs = {
        "dev_fit": (args.data_dir / "core" / "dev_fit.jsonl", REPO_ROOT / "data" / "core" / "dev_fit.jsonl"),
        "dev_cal": (args.data_dir / "core" / "dev_cal.jsonl", REPO_ROOT / "data" / "core" / "dev_cal.jsonl"),
        "eval": (args.data_dir / "core" / "eval.jsonl", REPO_ROOT / "data" / "core" / "eval.jsonl"),
        "temporal": (args.data_dir / "core" / "temporal.jsonl", REPO_ROOT / "data" / "core" / "temporal.jsonl"),
        "crisislext26": (args.data_dir / "external" / "crisislext26.jsonl", REPO_ROOT / "data" / "external" / "crisislext26.jsonl"),
        "rumoureval_reddit": (args.data_dir / "external" / "rumoureval_reddit.jsonl", REPO_ROOT / "data" / "external" / "rumoureval_reddit.jsonl"),
    }
    loaded = {
        k: load_verified_jsonl(jp, mp, args.research_mode)
        for k, (jp, mp) in split_specs.items()
    }
    texts = {
        k: [
            format_encoder_input(
                r["text"],
                r.get("is_reply", False),
                r.get("is_quote", False),
                r.get("has_media", False),
                protocol=args.protocol,
            )
            for r in rows
        ]
        for k, rows in loaded.items()
    }
    y_fit = np.array([int(r.get("admission_label", r.get("gold_label"))) for r in loaded["dev_fit"]], dtype=int)
    groups_fit = np.array([str(r.get("document_group_id", r.get("id", r.get("item_id")))) for r in loaded["dev_fit"]])
    y_cal = np.array([int(r.get("admission_label", r.get("gold_label"))) for r in loaded["dev_cal"]], dtype=int)
    micro_bs, grad_accum = batch_schedule_for_protocol(args.model, args.protocol)

    if args.protocol == "matched_scaling":
        sel_lr, sel_epochs = MATCHED_SCALING_N513_HP
        best_cv = float("nan")
        proto_label = "matched_scaling_n513"
    else:
        # 5-fold StratifiedGroupKFold CV strictly on DEV Fit
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260928)
        best_hp = None
        best_cv = -1.0
        for lr in LR_GRID:
            for epochs in EPOCH_GRID:
                fold_aucs = []
                for fold_idx, (tr, va) in enumerate(sgkf.split(texts["dev_fit"], y_fit, groups_fit)):
                    tr_texts = [texts["dev_fit"][i] for i in tr]
                    va_texts = [texts["dev_fit"][i] for i in va]
                    out = train_and_score_split(
                        cfg["repo_id"],
                        cfg["pinned_revision"],
                        cfg["precision"],
                        tr_texts,
                        y_fit[tr],
                        {"val": va_texts},
                        lr=lr,
                        epochs=epochs,
                        seed=20260928 + fold_idx,
                        max_length=cfg["max_length"],
                        micro_batch_size=micro_bs,
                        grad_accum=grad_accum,
                    )
                    fold_aucs.append(float(roc_auc_score(y_fit[va], out["val"])))
                mean_auc = float(np.mean(fold_aucs))
                if mean_auc > best_cv:
                    best_cv = mean_auc
                    best_hp = (lr, epochs)

        assert best_hp is not None
        sel_lr, sel_epochs = best_hp
        proto_label = "full_data_reference_5fold_cv"

    n_neg_cal = int(np.sum(y_cal == 0))
    k_nom = int(np.floor(0.20 * n_neg_cal))
    k_cp = max_fp_clopper_pearson(n_neg=n_neg_cal, alpha=0.20, delta=0.15)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {}
    summary: dict[str, Any] = {
        "model": args.model,
        "training_protocol": proto_label,
        "selected_lr": sel_lr,
        "selected_epochs": sel_epochs,
        "micro_batch_size": micro_bs,
        "grad_accum": grad_accum,
        "checkpoints_saved": bool(args.save_checkpoints_dir is not None),
        "seeds": {},
    }
    eval_keys = ["dev_cal", "eval", "temporal", "crisislext26", "rumoureval_reddit"]
    for seed in DEFAULT_SEEDS:
        ckpt_dir = (
            checkpoint_dir_for_seed(args.save_checkpoints_dir, args.model, seed, protocol=args.protocol)
            if args.save_checkpoints_dir is not None
            else None
        )
        preds = train_and_score_split(
            cfg["repo_id"],
            cfg["pinned_revision"],
            cfg["precision"],
            texts["dev_fit"],
            y_fit,
            {k: texts[k] for k in eval_keys},
            lr=sel_lr,
            epochs=sel_epochs,
            seed=seed,
            max_length=cfg["max_length"],
            micro_batch_size=micro_bs,
            grad_accum=grad_accum,
            save_checkpoint_dir=ckpt_dir,
            checkpoint_metadata={"model": args.model, "training_protocol": proto_label},
        )
        cal_nom = select_cal_threshold(y_cal, preds["dev_cal"], k_nom)
        cal_cp = select_cal_threshold(y_cal, preds["dev_cal"], k_cp)
        seed_entry: dict[str, Any] = {"Nominal": cal_nom, "CP": cal_cp}
        if ckpt_dir is not None:
            seed_entry["checkpoint_dir"] = ckpt_dir.name
        summary["seeds"][str(seed)] = seed_entry
        for sp in ["eval", "temporal", "crisislext26", "rumoureval_reddit"]:
            arrays[f"{sp}__s{seed}__score"] = preds[sp]
            arrays[f"{sp}__s{seed}__Nominal_pred"] = (preds[sp] >= cal_nom["threshold"]).astype(np.int8)
            arrays[f"{sp}__s{seed}__CP_pred"] = (preds[sp] >= cal_cp["threshold"]).astype(np.int8)

    np.savez_compressed(args.out_dir / f"{args.model}_predictions.npz", **arrays)
    (args.out_dir / f"{args.model}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Completed {args.model} (lr={sel_lr}, epochs={sel_epochs}, CV AUROC={best_cv:.4f}) -> {args.out_dir}")


if __name__ == "__main__":
    main()
