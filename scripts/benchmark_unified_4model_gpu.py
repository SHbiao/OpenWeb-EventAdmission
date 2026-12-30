#!/usr/bin/env python3
"""
Level-C GPU Entrypoint: Unified Standalone 4-Model Single-GPU Benchmark &
Full 1,253-Item LayerProbe Numerical Parity Audit.

Faithfully implements the exact experimental benchmark protocol used to generate
results/qlora_study/unified_4model_*.csv, timings/timings_*.npz, and
layerprobe_1253_parity_audit.csv:
  1. Standalone single-model GPU residency (isolated subprocess per model, 72%
     VRAM cap, expandable_segments, zero CPU offload).
  2. Identical timing window across all 4 systems: raw evidence -> live
     tokenization -> host-to-GPU transfer -> forward pass -> CPU readout
     (logit diff / linear probe) -> CUDA synchronize.
  3. Identical 10 excluded DEV Fit warmups and 2 balanced rounds for both
     single-stream (BS=1 across all 1,253 test items) and unbucketed batching
     (BS=1, 8, 16 on Eval+Temporal, n=893).
  4. Exact model architectures & truncation matching experimental checkpoints:
       - RoBERTa-base-FT: AutoModelForSequenceClassification (bf16), baseline_text,
         512-token right truncation, logits[:, 1] - logits[:, 0].
       - DeBERTa-v3-base-FT: AutoModelForSequenceClassification (fp32), baseline_text,
         512-token right truncation, logits[:, 1] - logits[:, 0].
       - Qwen2.5-7B-LayerProbe: AutoModelForCausalLM (4-bit NF4, SDPA), left-padded
         system+policy chat prompt, head-3,584+tail-512 truncation above 4,096 tokens,
         single-layer forward hook + CPU L2-norm / StandardScaler / linear readout.
       - Qwen2.5-7B-QLoRA: PeftModel (CAUSAL_LM) over 4-bit NF4 AutoModelForCausalLM,
         identical left-padded chat prompt & 4,096 head-3,584+tail-512 truncation,
         first-token logit difference logits[:, -1, yes_id] - logits[:, -1, no_id].
  5. Optional full 1,253-item numerical parity audit of live hooked Qwen2.5-7B
     LayerProbe against archived frozen predictions.
  6. All GPU memory values reported in binary GiB (bytes / 1024^3).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
from src.evaluation.metrics import compute_complete_stream_metrics  # noqa: E402
from src.layerprobe.probe import l2_normalize_rows  # noqa: E402

SYSTEMS = [
    "RoBERTa-base-FT",
    "DeBERTa-v3-base-FT",
    "Qwen2.5-7B-LayerProbe",
    "Qwen2.5-7B-QLoRA",
]
DEFAULT_THRESHOLDS_CONFIG = REPO_ROOT / "configs/standalone_cp_thresholds.json"


def baseline_text(rec: dict) -> str:
    body = rec.get("body") if rec.get("body") is not None else (rec.get("text") or "")
    return (
        f"{body}\nis_reply_{bool(rec.get('is_reply', False))} "
        f"is_quote_{bool(rec.get('is_quote', False))} "
        f"has_media_{bool(rec.get('has_media', False))}"
    )


def _load_fallback_thresholds(
    expected_backbone: str,
    thresholds_config_path: Path = DEFAULT_THRESHOLDS_CONFIG,
) -> Tuple[Optional[float], Optional[float], str]:
    if not thresholds_config_path.exists():
        return None, None, "unavailable"
    cfg = json.loads(thresholds_config_path.read_text(encoding="utf-8"))
    models = cfg.get("models", {})
    if expected_backbone not in models:
        return None, None, "unavailable"
    entry = models[expected_backbone]
    thr_cp = float(entry["LayerProbe_CP"]["threshold"]) if "LayerProbe_CP" in entry else None
    thr_nom = float(entry["LayerProbe_Nom"]["threshold"]) if "LayerProbe_Nom" in entry else None
    return thr_cp, thr_nom, "configs/standalone_cp_thresholds.json"


def load_probe_bundle(
    bundle_path: Path,
    *,
    expected_backbone: str = "Qwen2.5-7B",
    thresholds_config_path: Path = DEFAULT_THRESHOLDS_CONFIG,
) -> Dict[str, Any]:
    """Load a LayerProbe bundle from scripts/fit.py JSON (primary) or legacy NPZ.

    Verifies backbone identity (when recorded), positive 1-indexed layer number,
    matching finite standardization/linear parameters, and explicit threshold source.
    """
    bundle_path = Path(bundle_path)
    suffix = bundle_path.suffix.lower()

    if suffix == ".json":
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        if "layerprobe" not in bundle or not isinstance(bundle["layerprobe"], dict):
            raise KeyError(f"{bundle_path}: fit.py JSON bundle missing 'layerprobe' object.")
        backbone = bundle.get("backbone")
        if backbone is not None and expected_backbone and str(backbone) != expected_backbone:
            raise ValueError(
                f"{bundle_path}: bundle backbone '{backbone}' does not match expected '{expected_backbone}'."
            )
        lp = bundle["layerprobe"]
        for req in ("layer", "scaler_mean", "scaler_scale", "coef", "intercept"):
            if req not in lp:
                raise KeyError(f"{bundle_path}: layerprobe object missing required key '{req}'.")
        layer_idx = int(lp["layer"])
        scaler_mean = np.asarray(lp["scaler_mean"], dtype=np.float64).reshape(-1)
        scaler_scale = np.asarray(lp["scaler_scale"], dtype=np.float64).reshape(-1)
        coef = np.asarray(lp["coef"], dtype=np.float64).reshape(-1)
        intercept = float(np.asarray(lp["intercept"], dtype=np.float64).reshape(-1)[0])

        ops = bundle.get("operating_points", {})
        if (
            isinstance(ops, dict)
            and "LayerProbe_CP" in ops
            and "LayerProbe_Nom" in ops
            and "threshold" in ops["LayerProbe_CP"]
            and "threshold" in ops["LayerProbe_Nom"]
        ):
            thr_cp: Optional[float] = float(ops["LayerProbe_CP"]["threshold"])
            thr_nom: Optional[float] = float(ops["LayerProbe_Nom"]["threshold"])
            thr_source = "bundle.operating_points"
        else:
            thr_cp, thr_nom, thr_source = _load_fallback_thresholds(expected_backbone, thresholds_config_path)
        fmt = "fit_json"
    elif suffix == ".npz":
        with np.load(bundle_path, allow_pickle=False) as probe:
            backbone_raw = probe["backbone"] if "backbone" in probe.files else None
            backbone = str(np.asarray(backbone_raw).item()) if backbone_raw is not None else None
            if backbone is not None and expected_backbone and backbone != expected_backbone:
                raise ValueError(
                    f"{bundle_path}: legacy NPZ backbone '{backbone}' does not match expected '{expected_backbone}'."
                )
            if "layer_idx" in probe.files:
                layer_idx = int(np.asarray(probe["layer_idx"]).item())
            elif "layer" in probe.files:
                layer_idx = int(np.asarray(probe["layer"]).item())
            else:
                raise KeyError(f"{bundle_path}: legacy NPZ missing 'layer_idx' (or 'layer').")
            for req in ("scaler_mean", "scaler_scale", "coef", "intercept"):
                if req not in probe.files:
                    raise KeyError(f"{bundle_path}: legacy NPZ missing required array '{req}'.")
            scaler_mean = np.asarray(probe["scaler_mean"], dtype=np.float64).reshape(-1)
            scaler_scale = np.asarray(probe["scaler_scale"], dtype=np.float64).reshape(-1)
            coef = np.asarray(probe["coef"], dtype=np.float64).reshape(-1)
            intercept = float(np.asarray(probe["intercept"], dtype=np.float64).reshape(-1)[0])

            if "threshold_cp" in probe.files and "threshold_nom" in probe.files:
                thr_cp = float(np.asarray(probe["threshold_cp"]).reshape(-1)[0])
                thr_nom = float(np.asarray(probe["threshold_nom"]).reshape(-1)[0])
                thr_source = "legacy_npz"
            else:
                thr_cp, thr_nom, thr_source = _load_fallback_thresholds(expected_backbone, thresholds_config_path)
        fmt = "legacy_npz"
    else:
        raise ValueError(
            f"{bundle_path}: unsupported probe bundle extension '{suffix}'. Expected '.json' (scripts/fit.py) or '.npz'."
        )

    if layer_idx < 1:
        raise ValueError(f"{bundle_path}: layer index must be >= 1 (1-indexed transformer block), got {layer_idx}.")
    dim = len(scaler_mean)
    if dim == 0 or len(scaler_scale) != dim or len(coef) != dim:
        raise ValueError(
            f"{bundle_path}: parameter dimension mismatch: mean={len(scaler_mean)}, "
            f"scale={len(scaler_scale)}, coef={len(coef)}."
        )
    if not (
        np.all(np.isfinite(scaler_mean))
        and np.all(np.isfinite(scaler_scale))
        and np.all(scaler_scale > 0.0)
        and np.all(np.isfinite(coef))
        and np.isfinite(intercept)
    ):
        raise ValueError(f"{bundle_path}: non-finite or non-positive probe parameters detected.")

    return {
        "format": fmt,
        "backbone": backbone or expected_backbone,
        "layer_idx": layer_idx,
        "scaler_mean": scaler_mean,
        "scaler_scale": scaler_scale,
        "coef": coef,
        "intercept": intercept,
        "threshold_cp": thr_cp,
        "threshold_nom": thr_nom,
        "threshold_source": thr_source,
    }


def score_probe_hidden_states(h: np.ndarray, probe_spec: Dict[str, Any]) -> np.ndarray:
    """Compute LayerProbe decision scores matching src.layerprobe.probe.LayerProbe.score()."""
    h_2d = np.atleast_2d(np.asarray(h, dtype=np.float32))
    h_norm = l2_normalize_rows(h_2d).astype(np.float64)
    xs = (h_norm - probe_spec["scaler_mean"]) / probe_spec["scaler_scale"]
    if not np.all(np.isfinite(xs)):
        raise ValueError("Non-finite standardized features in score_probe_hidden_states.")
    scores = xs @ probe_spec["coef"] + float(probe_spec["intercept"])
    if not np.all(np.isfinite(scores)):
        raise ValueError("Non-finite LayerProbe scores detected.")
    return scores.astype(np.float64)


def validate_qlora_adapter_dir(adapter_dir: Path, expected_base_model: Optional[str] = None) -> Dict[str, Any]:
    """Verify QLoRA adapter directory saved by scripts/train_qlora_strict_cv.py matches CAUSAL_LM interface."""
    adapter_dir = Path(adapter_dir)
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"QLoRA adapter directory missing adapter_config.json: {adapter_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("peft_type") != "LORA":
        raise ValueError(f"{cfg_path}: expected peft_type='LORA', got {cfg.get('peft_type')!r}.")
    if cfg.get("task_type") != "CAUSAL_LM":
        raise ValueError(f"{cfg_path}: expected task_type='CAUSAL_LM', got {cfg.get('task_type')!r}.")
    base_ref = cfg.get("base_model_name_or_path")
    if expected_base_model and base_ref:
        exp_tail = Path(str(expected_base_model)).name.lower()
        got_tail = Path(str(base_ref)).name.lower()
        if exp_tail != got_tail:
            raise ValueError(
                f"{cfg_path}: adapter base_model_name_or_path '{base_ref}' incompatible with --qwen-base '{expected_base_model}'."
            )
    return cfg


def run_worker(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if torch.cuda.is_available() and 0.0 < args.vram_cap_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_cap_fraction, 0)
    device = torch.device("cuda:0")

    splits = load_hydrated_splits(args.hydrated_data_dir)
    warmup_evs = splits["dev_fit"][:10]
    cohorts: List[Tuple[str, List[dict], List[int]]] = [
        ("Eval", splits["eval"], [int(r["admission_label"]) for r in splits["eval"]]),
        ("Temporal", splits["temporal"], [int(r["admission_label"]) for r in splits["temporal"]]),
        ("CrisisLexT26", splits["crisislext26"], [int(r["admission_label"]) for r in splits["crisislext26"]]),
        (
            "RumourEval2019_Reddit",
            splits["rumoureval_reddit"],
            [int(r["admission_label"]) for r in splits["rumoureval_reddit"]],
        ),
    ]
    all_evs = [ev for _, evs, _ in cohorts for ev in evs]
    et_evs = cohorts[0][1] + cohorts[1][1]
    assert len(all_evs) == 1253 and len(et_evs) == 893

    system_key = args.worker_model
    probe_spec: Optional[Dict[str, Any]] = None
    if system_key in ("RoBERTa-base-FT", "DeBERTa-v3-base-FT"):
        is_rob = system_key == "RoBERTa-base-FT"
        ckpt = args.roberta_ckpt if is_rob else args.deberta_ckpt
        precision = "bf16" if is_rob else "fp32"
        dtype = torch.bfloat16 if is_rob else torch.float32
        tok = AutoTokenizer.from_pretrained(ckpt, use_fast=False)
        mod = AutoModelForSequenceClassification.from_pretrained(ckpt, dtype=dtype).to(device).eval()

        @torch.inference_mode()
        def infer_batch(evs: List[dict]) -> np.ndarray:
            texts = [baseline_text(e) for e in evs]
            enc = tok(texts, truncation=True, max_length=512, padding=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=is_rob):
                logits = mod(**enc).logits
            return (logits[:, 1] - logits[:, 0]).float().cpu().numpy()

    elif system_key in ("Qwen2.5-7B-LayerProbe", "Qwen2.5-7B-QLoRA"):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        tok = AutoTokenizer.from_pretrained(args.qwen_base, trust_remote_code=False)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        yes_id = tok.encode("yes", add_special_tokens=False)[0]
        no_id = tok.encode("no", add_special_tokens=False)[0]

        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            args.qwen_base,
            trust_remote_code=False,
            quantization_config=qcfg,
            device_map={"": "cuda:0"},
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).eval()

        def tokenize_llm_batch(evs: List[dict]) -> Tuple[torch.Tensor, torch.Tensor]:
            seqs = []
            for ev in evs:
                user = DIRECT_PROMPT.format(text=display_evidence(ev))
                rendered = tok.apply_chat_template(
                    [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                seqs.append(truncate_head_tail(tok.encode(rendered, add_special_tokens=False)))
            max_l = max(len(x) for x in seqs)
            pad_id = tok.pad_token_id
            inp_arr = np.full((len(seqs), max_l), pad_id, dtype=np.int64)
            att_arr = np.zeros((len(seqs), max_l), dtype=np.int64)
            for bi, seq in enumerate(seqs):
                inp_arr[bi, max_l - len(seq) :] = seq
                att_arr[bi, max_l - len(seq) :] = 1
            return (
                torch.tensor(inp_arr, dtype=torch.long, device=device),
                torch.tensor(att_arr, dtype=torch.long, device=device),
            )

        probe_spec: Optional[Dict[str, Any]] = None
        if system_key == "Qwen2.5-7B-LayerProbe":
            precision = "NF4"
            probe_spec = load_probe_bundle(args.probe_bundle, expected_backbone="Qwen2.5-7B")
            lp_layer = int(probe_spec["layer_idx"])
            captured: Dict[str, torch.Tensor] = {}

            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured["h"] = h[:, -1, :].detach()

            base.model.layers[lp_layer - 1].register_forward_hook(_hook)

            @torch.inference_mode()
            def infer_batch(evs: List[dict]) -> np.ndarray:
                inp_t, att_t = tokenize_llm_batch(evs)
                _ = base.model(input_ids=inp_t, attention_mask=att_t, use_cache=False, output_hidden_states=False)
                h = captured["h"].float().cpu().numpy()
                return score_probe_hidden_states(h, probe_spec)

        else:
            precision = "NF4+LoRA"
            validate_qlora_adapter_dir(args.qlora_adapter, expected_base_model=args.qwen_base)
            mod = PeftModel.from_pretrained(base, args.qlora_adapter).eval()

            @torch.inference_mode()
            def infer_batch(evs: List[dict]) -> np.ndarray:
                inp_t, att_t = tokenize_llm_batch(evs)
                out = mod(input_ids=inp_t, attention_mask=att_t, use_cache=False, logits_to_keep=1)
                return (out.logits[:, -1, yes_id] - out.logits[:, -1, no_id]).float().cpu().numpy()
    else:
        raise ValueError(system_key)

    # 1. Single-stream BS=1 across all 1,253 items (10 warmups + 2 rounds)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for w in warmup_evs:
        _ = infer_batch([w])
    torch.cuda.synchronize()

    times_ms = np.zeros((2, len(all_evs)), dtype=np.float64)
    live_scores_r0 = np.zeros(len(all_evs), dtype=np.float64)
    for rnd in range(2):
        for i, ev in enumerate(all_evs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sc = infer_batch([ev])
            torch.cuda.synchronize()
            times_ms[rnd, i] = (time.perf_counter() - t0) * 1000.0
            if rnd == 0:
                live_scores_r0[i] = float(sc[0])
    peak_bs1_gib = round(float(torch.cuda.max_memory_allocated() / (1024**3)), 3)

    # Optional 1,253-item numerical parity audit against repo archived LayerProbe predictions
    parity_rows = []
    if system_key == "Qwen2.5-7B-LayerProbe" and not args.skip_parity_audit:
        assert probe_spec is not None
        cz = np.load(REPO_ROOT / "results/predictions/core_eval_temporal_predictions.npz", allow_pickle=False)
        ez = np.load(REPO_ROOT / "results/predictions/external_360_predictions.npz", allow_pickle=False)
        if probe_spec["threshold_cp"] is None or probe_spec["threshold_nom"] is None:
            raise ValueError("LayerProbe CP/Nominal thresholds unavailable for parity audit.")
        thr_cp = float(probe_spec["threshold_cp"])
        thr_nom = float(probe_spec["threshold_nom"])
        offset = 0
        for cname, evs, ys in cohorts:
            m_n = len(evs)
            live_sc = live_scores_r0[offset : offset + m_n]
            y_arr = np.asarray(ys, dtype=np.int8)
            if cname == "Eval":
                ref_sc = cz["eval__Qwen2_5_7B__LayerProbe__score"].astype(np.float64)
                ref_cp = cz["eval__Qwen2_5_7B__LayerProbe__CP_pred"].astype(np.int8)
                ref_nom = cz["eval__Qwen2_5_7B__LayerProbe__Nom_pred"].astype(np.int8)
            elif cname == "Temporal":
                ref_sc = cz["temporal__Qwen2_5_7B__LayerProbe__score"].astype(np.float64)
                ref_cp = cz["temporal__Qwen2_5_7B__LayerProbe__CP_pred"].astype(np.int8)
                ref_nom = cz["temporal__Qwen2_5_7B__LayerProbe__Nom_pred"].astype(np.int8)
            else:
                msk = ez["datasets"] == cname
                ref_sc = ez["Qwen2_5_7B__LayerProbe__score"][msk].astype(np.float64)
                ref_cp = ez["Qwen2_5_7B__LayerProbe__CP_pred"][msk].astype(np.int8)
                ref_nom = ez["Qwen2_5_7B__LayerProbe__Nom_pred"][msk].astype(np.int8)
            live_cp = apply_threshold(live_sc, thr_cp)
            live_nom = apply_threshold(live_sc, thr_nom)
            m_live = compute_complete_stream_metrics(y_arr, live_cp, scores=live_sc)
            m_ref = compute_complete_stream_metrics(y_arr, ref_cp, scores=ref_sc)
            abs_diff = np.abs(live_sc - ref_sc)
            parity_rows.append(
                {
                    "dataset": cname,
                    "n_items": m_n,
                    "max_abs_diff": round(float(np.max(abs_diff)), 8),
                    "mean_abs_diff": round(float(np.mean(abs_diff)), 8),
                    "p99_abs_diff": round(float(np.percentile(abs_diff, 99)), 8),
                    "cp_decision_flips": int(np.sum(live_cp != ref_cp)),
                    "nom_decision_flips": int(np.sum(live_nom != ref_nom)),
                    "delta_auroc_pp": round((float(m_live["AUROC"]) - float(m_ref["AUROC"])) * 100.0, 6),
                    "delta_cp_f1_pp": round((float(m_live["F1"]) - float(m_ref["F1"])) * 100.0, 6),
                }
            )
            offset += m_n

    bs1_rows = []
    offset = 0
    for cname, evs, _ in cohorts:
        m_n = len(evs)
        arr = times_ms[:, offset : offset + m_n].reshape(-1)
        bs1_rows.append(
            {
                "dataset": cname,
                "n_items": m_n,
                "n_raw_runs": int(len(arr)),
                "system": system_key,
                "precision": precision,
                "mean_ms": round(float(np.mean(arr)), 3),
                "median_ms": round(float(np.median(arr)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "p99_ms": round(float(np.percentile(arr, 99)), 3),
                "peak_vram_gib": peak_bs1_gib,
            }
        )
        offset += m_n

    # 2. Unbucketed GPU batching (BS=1, 8, 16) on Eval+Temporal (n=893, 2 balanced rounds)
    batch_rows = []
    for bs in (1, 8, 16):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            round_secs = []
            for _ in range(2):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for i in range(0, len(et_evs), bs):
                    _ = infer_batch(et_evs[i : i + bs])
                torch.cuda.synchronize()
                round_secs.append(time.perf_counter() - t0)
            mean_sec = float(np.mean(round_secs))
            batch_rows.append(
                {
                    "system": system_key,
                    "precision": precision,
                    "batch_size": bs,
                    "n_items": len(et_evs),
                    "rounds": 2,
                    "status": "PASS",
                    "mean_round_sec": round(mean_sec, 3),
                    "items_per_sec": round(len(et_evs) / mean_sec, 3),
                    "peak_vram_gib": round(float(torch.cuda.max_memory_allocated() / (1024**3)), 3),
                }
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch_rows.append(
                {
                    "system": system_key,
                    "precision": precision,
                    "batch_size": bs,
                    "n_items": len(et_evs),
                    "rounds": 2,
                    "status": "OOM_NO_CPU_OFFLOAD",
                    "mean_round_sec": "",
                    "items_per_sec": "",
                    "peak_vram_gib": "",
                }
            )

    safe = system_key.replace(".", "_").replace("-", "_")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    worker_payload: Dict[str, Any] = {"bs1": bs1_rows, "batch": batch_rows, "parity": parity_rows}
    if system_key == "Qwen2.5-7B-LayerProbe" and probe_spec is not None:
        worker_payload["probe_bundle_info"] = {
            "format": probe_spec["format"],
            "backbone": probe_spec["backbone"],
            "layer_idx": probe_spec["layer_idx"],
            "threshold_source": probe_spec["threshold_source"],
            "threshold_cp": probe_spec["threshold_cp"],
            "threshold_nom": probe_spec["threshold_nom"],
        }
    (args.output_dir / f"worker_{safe}.json").write_text(
        json.dumps(worker_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(args.output_dir / f"timings_{safe}.npz", bs1_ms=times_ms.astype(np.float32))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified standalone 4-model single-GPU benchmark")
    parser.add_argument("--hydrated-data-dir", type=Path, required=True)
    parser.add_argument("--roberta-ckpt", type=Path, required=True)
    parser.add_argument("--deberta-ckpt", type=Path, required=True)
    parser.add_argument("--qwen-base", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--qlora-adapter", type=Path, required=True)
    parser.add_argument(
        "--probe-bundle",
        type=Path,
        required=True,
        help="Path to scripts/fit.py JSON bundle (primary) or legacy LayerProbe NPZ.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vram-cap-fraction", type=float, default=0.72)
    parser.add_argument("--skip-parity-audit", action="store_true")
    parser.add_argument("--worker-model", type=str, default="")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.worker_model:
        return run_worker(args)

    all_bs1, all_batch, all_parity = [], [], []
    for sk in SYSTEMS:
        cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker-model", sk]
        subprocess.run(cmd, check=True)
        safe = sk.replace(".", "_").replace("-", "_")
        d = json.loads((args.output_dir / f"worker_{safe}.json").read_text(encoding="utf-8"))
        all_bs1.extend(d["bs1"])
        all_batch.extend(d["batch"])
        all_parity.extend(d["parity"])

    for fname, rows in [
        ("unified_4model_single_stream.csv", all_bs1),
        ("unified_4model_batching.csv", all_batch),
    ]:
        with (args.output_dir / fname).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    if all_parity:
        with (args.output_dir / "layerprobe_1253_parity_audit.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_parity[0].keys()))
            w.writeheader()
            w.writerows(all_parity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
