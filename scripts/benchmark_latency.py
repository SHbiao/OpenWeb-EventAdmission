#!/usr/bin/env python3
"""Single-Stream End-to-End GPU Latency Benchmark (LayerProbe vs. ConfCascade-Probe CP).

Reuses the repository's official preprocessing, BGE-M3 + LR scoring, LayerProbe, ConfCascade
OOD/routing/fusion, and Clopper-Pearson thresholding modules directly (no duplicated formulas).

Two explicit execution modes:
  - --mode formal: Runs the full paper protocol over the fixed 1,253-item stream
    (Eval 564 + Temporal 329 + CrisisLexT26 180 + RumourEval 2019 Reddit 180), verified
    against the repository's public dehydrated data/ manifests (IDs, order, split membership,
    canonical text SHA-256, and structural metadata) and paired with the exact 10 DEV Fit
    warmup items (5 expected early-reject + 5 expected escalate) in configs/latency_protocol.json.
    Executes two alternating paired rounds with per-path warmups excluded from timing and counts:
      Round 1: LP warmup -> LP measurement -> CC warmup -> CC measurement
      Round 2: CC warmup -> CC measurement -> LP warmup -> LP measurement
    Compares live predictions and Tier-0 routing against the public frozen prediction archives
    by public item ID without hardcoding or overriding live outputs.
  - --mode debug: Lightweight single-split / bounded-item benchmark for local testing; output is
    explicitly tagged formal_paper_reproduction=False and protocol_completed=False.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines.fusion import score_bge_lr_head
from src.baselines.prompts import build_baseline_text, build_displayed_item
from src.confcascade.calibration import apply_threshold
from src.confcascade.cascade import ConfCascade
from src.layerprobe.probe import LayerProbe


REQUIRED_PROMPT_KEYS = ("system_binary", "direct_prompt", "display_evidence_template")
DEFAULT_PROTOCOL_PATH = REPO_ROOT / "configs/latency_protocol.json"
DEFAULT_PUBLIC_DATA_DIR = REPO_ROOT / "data"
DEFAULT_PREDICTIONS_DIR = REPO_ROOT / "results/predictions"
STRUCTURAL_METADATA_KEYS = ("published_utc", "is_reply", "is_quote", "has_media")


def canonical_text_sha256(text: str) -> str:
    """Unified canonical SHA-256 matching scripts/prepare_data.py."""
    norm = re.sub(r"\s+", " ", (text or "").strip()).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def safe_name(bb: str) -> str:
    return re.sub(r"[.-]", "_", bb)


def load_latency_protocol(protocol_path: Path = DEFAULT_PROTOCOL_PATH) -> Dict[str, Any]:
    """Load formal latency protocol configuration (stream specs, 10 public warmup IDs, round order)."""
    cfg = json.loads(protocol_path.read_text(encoding="utf-8"))
    warmup_ids = list(cfg["warmup"]["public_ids"])
    if len(warmup_ids) != int(cfg["warmup"]["expected_n"]) or len(set(warmup_ids)) != len(warmup_ids):
        raise ValueError(f"Invalid warmup public_ids in {protocol_path}")
    return cfg


def validate_prompts_config(prompts_cfg: Dict[str, Any]) -> Dict[str, str]:
    """Validate that configs/prompts.json provides all required formal keys."""
    missing = [k for k in REQUIRED_PROMPT_KEYS if k not in prompts_cfg or not prompts_cfg[k]]
    if missing:
        raise KeyError(f"configs/prompts.json missing required key(s): {missing}")
    return {k: str(prompts_cfg[k]) for k in REQUIRED_PROMPT_KEYS}


def load_model_bundle(bundle_path: Path) -> Dict[str, Any]:
    """Load an official scripts/fit.py bundle (.json + sibling .ood.npz with E_fit_l2)."""
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    ood_path = bundle_path.with_suffix(".ood.npz")
    if not ood_path.exists():
        raise FileNotFoundError(f"Expected sibling OOD archive not found: {ood_path}")
    with np.load(ood_path, allow_pickle=False) as ood_npz:
        if "E_fit_l2" not in ood_npz.files:
            raise KeyError(f"{ood_path} must contain 'E_fit_l2' (found: {ood_npz.files})")
        E_fit_l2 = np.asarray(ood_npz["E_fit_l2"], dtype=np.float32)

    for req_key in ("backbone", "bge_head", "layerprobe", "confcascade_probe", "operating_points"):
        if req_key not in bundle:
            raise KeyError(f"Model bundle {bundle_path} missing required key '{req_key}'")

    ops = bundle["operating_points"]
    for op_key in ("LayerProbe_Nom", "ConfCascade_Probe_CP"):
        if op_key not in ops or "threshold" not in ops[op_key]:
            raise KeyError(f"Model bundle operating_points missing '{op_key}.threshold'")

    lp = LayerProbe.from_dict(bundle["layerprobe"])
    cc = ConfCascade.from_dict(bundle["confcascade_probe"], E_fit_l2)
    bge_head = bundle["bge_head"]

    return {
        "bundle": bundle,
        "backbone": str(bundle["backbone"]),
        "bge_head": bge_head,
        "layerprobe": lp,
        "confcascade": cc,
        "E_fit_l2": E_fit_l2,
        "tau_lp_nom": float(ops["LayerProbe_Nom"]["threshold"]),
        "tau_cc_cp": float(ops["ConfCascade_Probe_CP"]["threshold"]),
    }


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_public_manifest(public_path: Path) -> List[Dict[str, Any]]:
    """Read trusted public dehydrated metadata (strictly excluding admission_label)."""
    rows = _read_jsonl(public_path)
    manifest: List[Dict[str, Any]] = []
    seen = set()
    for r in rows:
        pid = str(r["id"])
        if pid in seen:
            raise ValueError(f"Duplicate ID {pid} in public manifest {public_path}")
        seen.add(pid)
        manifest.append({
            "id": pid,
            "text_sha256": str(r["text_sha256"]),
            "published_utc": str(r["published_utc"]),
            "is_reply": bool(r["is_reply"]),
            "is_quote": bool(r["is_quote"]),
            "has_media": bool(r["has_media"]),
        })
    return manifest


def _validate_record_against_public(
    rec: Dict[str, Any],
    pub: Dict[str, Any],
    source_path: Path,
) -> Tuple[bool, List[str]]:
    """Verify text SHA-256 and structural metadata strictly against the trusted public manifest."""
    errors: List[str] = []
    rec_id = str(rec.get("id", ""))
    if rec_id != pub["id"]:
        errors.append(f"id mismatch: got {rec_id!r}, expected {pub['id']!r}")

    text = rec.get("text")
    if not text or not isinstance(text, str):
        errors.append(f"null/empty text for {pub['id']}")
    else:
        actual_sha = canonical_text_sha256(text)
        if actual_sha != pub["text_sha256"]:
            errors.append(
                f"canonical text_sha256 mismatch for {pub['id']} vs public manifest "
                f"(got {actual_sha[:12]}..., expected {pub['text_sha256'][:12]}...)"
            )

    local_sha = rec.get("text_sha256")
    if local_sha is not None and str(local_sha) != pub["text_sha256"]:
        errors.append(f"local text_sha256 field disagrees with public manifest for {pub['id']}")

    if rec.get("text_verified") is False:
        errors.append(f"text_verified=False for {pub['id']}")

    if "published_utc" not in rec or rec["published_utc"] is None:
        errors.append(f"missing published_utc for {pub['id']}")
    elif str(rec["published_utc"]) != pub["published_utc"]:
        errors.append(
            f"published_utc mismatch for {pub['id']}: got {rec['published_utc']!r}, expected {pub['published_utc']!r}"
        )

    for bkey in ("is_reply", "is_quote", "has_media"):
        if bkey not in rec or not isinstance(rec[bkey], bool):
            errors.append(f"missing/non-bool {bkey} for {pub['id']} in {source_path}")
        elif rec[bkey] != pub[bkey]:
            errors.append(
                f"{bkey} mismatch for {pub['id']}: got {rec[bkey]!r}, expected {pub[bkey]!r}"
            )

    return len(errors) == 0, errors


def load_verified_records(
    path: Path,
    dataset_label: Optional[str] = None,
    allow_unverified: bool = False,
    public_manifest_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Load reconstructed JSONL records and enforce integrity verification.

    Never reads admission_label during inference/timing.
    When public_manifest_path is provided, IDs, order, uniqueness, canonical text_sha256,
    and structural metadata (published_utc, is_reply, is_quote, has_media) are verified
    strictly against the repository's public dehydrated manifest (never trusting local hashes alone).
    """
    raw_rows = _read_jsonl(path)

    # Reject duplicate IDs within any input file
    seen_ids = set()
    dup_ids: List[str] = []
    for rec in raw_rows:
        rid = str(rec.get("id", ""))
        if rid in seen_ids:
            dup_ids.append(rid)
        seen_ids.add(rid)
    if dup_ids:
        raise ValueError(f"Duplicate public ID(s) detected in {path}: {dup_ids[:5]}")

    if public_manifest_path is not None:
        pub_rows = _load_public_manifest(public_manifest_path)
        pub_ids = [p["id"] for p in pub_rows]
        local_ids = [str(r.get("id", "")) for r in raw_rows]

        missing = [pid for pid in pub_ids if pid not in seen_ids]
        extra = [rid for rid in local_ids if rid not in set(pub_ids)]
        if missing or extra:
            raise ValueError(
                f"Public ID set mismatch in {path} vs {public_manifest_path}: "
                f"missing={len(missing)} ({missing[:3]}), extra/cross-split={len(extra)} ({extra[:3]})."
            )
        if local_ids != pub_ids:
            raise ValueError(
                f"Public ID order mismatch in {path} vs {public_manifest_path}: "
                "formal evaluation requires exact canonical split ordering."
            )

        sanitized: List[Dict[str, Any]] = []
        all_verified = True
        for rec, pub in zip(raw_rows, pub_rows):
            ok, errs = _validate_record_against_public(rec, pub, path)
            if not ok:
                all_verified = False
                if not allow_unverified:
                    raise ValueError(f"Manifest verification failed in {path}: {'; '.join(errs)}")
            sanitized.append({
                "id": pub["id"],
                "dataset": dataset_label or str(rec.get("dataset") or rec.get("split") or path.stem),
                "text": rec["text"],
                "published_utc": str(rec.get("published_utc", "unknown")),
                "is_reply": bool(rec.get("is_reply", False)),
                "is_quote": bool(rec.get("is_quote", False)),
                "has_media": bool(rec.get("has_media", False)),
            })
        return sanitized, all_verified

    # Standalone debug-file validation (no public manifest supplied)
    sanitized = []
    all_verified = True
    for rec in raw_rows:
        text = rec.get("text")
        if not text or not isinstance(text, str):
            raise RuntimeError(
                f"Record {rec.get('id')} in {path} has null/empty text. "
                "Run scripts/prepare_data.py to reconstruct local text first."
            )
        expected_sha = rec.get("text_sha256")
        hash_ok = bool(expected_sha) and (canonical_text_sha256(text) == expected_sha)
        flag_ok = rec.get("text_verified") is not False
        if not (hash_ok and flag_ok):
            all_verified = False
            if not allow_unverified:
                raise ValueError(
                    f"Record {rec.get('id')} in {path} failed canonical text_sha256 verification "
                    "(or has text_verified=False). Pass --allow-unverified only in --mode debug."
                )
        sanitized.append({
            "id": str(rec["id"]),
            "dataset": dataset_label or str(rec.get("dataset") or rec.get("split") or path.stem),
            "text": text,
            "published_utc": str(rec.get("published_utc", "unknown")),
            "is_reply": bool(rec.get("is_reply", False)),
            "is_quote": bool(rec.get("is_quote", False)),
            "has_media": bool(rec.get("has_media", False)),
        })
    return sanitized, all_verified


def load_formal_stream_and_warmup(
    data_dir: Path,
    public_data_dir: Path = DEFAULT_PUBLIC_DATA_DIR,
    protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    allow_unverified: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Load fixed 1,253-item blind test stream + exact 10 DEV Fit warmup items verified against public data/."""
    protocol = load_latency_protocol(protocol_path)
    warmup_rel = protocol["warmup"]["rel_path"]
    warmup_public_ids: List[str] = list(protocol["warmup"]["public_ids"])

    # Verify DEV Fit warmup items against public core/dev_fit.jsonl manifest (exact ID, hash, structural metadata)
    pub_fit_rows = _load_public_manifest(public_data_dir / warmup_rel)
    pub_fit_map = {r["id"]: r for r in pub_fit_rows}
    for wid in warmup_public_ids:
        if wid not in pub_fit_map:
            raise KeyError(f"Configured warmup ID {wid} not found in public {warmup_rel}")

    local_fit_raw = _read_jsonl(data_dir / warmup_rel)
    local_fit_map: Dict[str, Dict[str, Any]] = {}
    for rec in local_fit_raw:
        rid = str(rec.get("id", ""))
        if rid in local_fit_map:
            raise ValueError(f"Duplicate public ID {rid} in {data_dir / warmup_rel}")
        local_fit_map[rid] = rec

    warmup_items: List[Dict[str, Any]] = []
    warmup_all_ver = True
    for wid in warmup_public_ids:
        if wid not in local_fit_map:
            raise ValueError(f"Missing required formal warmup ID {wid} in {data_dir / warmup_rel}")
        rec = local_fit_map[wid]
        pub = pub_fit_map[wid]
        ok, errs = _validate_record_against_public(rec, pub, data_dir / warmup_rel)
        if not ok:
            warmup_all_ver = False
            if not allow_unverified:
                raise ValueError(f"Warmup verification failed for {wid}: {'; '.join(errs)}")
        warmup_items.append({
            "id": wid,
            "dataset": "DEV_Fit_Warmup",
            "text": rec["text"],
            "published_utc": str(rec["published_utc"]),
            "is_reply": bool(rec["is_reply"]),
            "is_quote": bool(rec["is_quote"]),
            "has_media": bool(rec["has_media"]),
        })

    # Verify all 4 test splits strictly against public manifests
    stream: List[Dict[str, Any]] = []
    stream_all_ver = True
    global_seen: set[str] = set()
    for spec in protocol["stream_specs"]:
        ds_label = str(spec["dataset"])
        rel_path = str(spec["rel_path"])
        expected_n = int(spec["expected_n"])
        rows, ver = load_verified_records(
            data_dir / rel_path,
            dataset_label=ds_label,
            allow_unverified=allow_unverified,
            public_manifest_path=public_data_dir / rel_path,
        )
        if len(rows) != expected_n:
            raise ValueError(f"{rel_path}: expected {expected_n} items for formal stream, got {len(rows)}.")
        for r in rows:
            if r["id"] in global_seen:
                raise ValueError(f"Cross-split duplicate ID detected in formal stream: {r['id']}")
            global_seen.add(r["id"])
        stream.extend(rows)
        stream_all_ver = stream_all_ver and ver

    expected_total = int(protocol["total_stream_items"])
    if len(stream) != expected_total or len(global_seen) != expected_total:
        raise ValueError(f"Formal stream requires {expected_total} unique items, got {len(stream)} ({len(global_seen)} unique).")
    if not set(warmup_public_ids).isdisjoint(global_seen):
        raise ValueError("Warmup IDs must be strictly disjoint from the 1,253 test stream IDs.")

    all_ver = bool(warmup_all_ver and stream_all_ver)
    integrity_info = {
        "input_integrity_verified": all_ver,
        "all_hash_verified": all_ver,
        "unique_test_ids": len(global_seen),
        "warmup_public_ids": warmup_public_ids,
        "warmup_verified": bool(warmup_all_ver and len(warmup_items) == len(warmup_public_ids)),
        "metadata_verified": all_ver,
        "order_verified": True,
    }
    return stream, warmup_items, integrity_info


def load_frozen_reference_predictions(
    items: Sequence[Dict[str, Any]],
    backbone: str,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
) -> Dict[str, np.ndarray]:
    """Load and align public frozen reference predictions & Tier-0 routing strictly by public item ID."""
    sn = safe_name(backbone)
    core_path = predictions_dir / "core_eval_temporal_predictions.npz"
    ext_path = predictions_dir / "external_360_predictions.npz"
    if not core_path.exists() or not ext_path.exists():
        raise FileNotFoundError(f"Public frozen prediction archives missing in {predictions_dir}")

    lookup: Dict[str, Tuple[str, int, int, int]] = {}
    with np.load(core_path, allow_pickle=False) as cz:
        for split_prefix, ds_label in (("eval__", "Eval"), ("temporal__", "Temporal")):
            ids = [str(x) for x in cz[f"{split_prefix}item_ids"]]
            lp_p = np.asarray(cz[f"{split_prefix}{sn}__LayerProbe__Nom_pred"], dtype=np.int8)
            cc_p = np.asarray(cz[f"{split_prefix}{sn}__ConfCascade_Probe__CP_pred"], dtype=np.int8)
            er_f = np.asarray(cz[f"{split_prefix}shared__early_reject_flag"], dtype=np.int8)
            for i, pid in enumerate(ids):
                lookup[pid] = (ds_label, int(lp_p[i]), int(cc_p[i]), int(er_f[i]))

    with np.load(ext_path, allow_pickle=False) as ez:
        ids = [str(x) for x in ez["item_ids"]]
        dss = [str(x) for x in ez["datasets"]]
        lp_p = np.asarray(ez[f"{sn}__LayerProbe__Nom_pred"], dtype=np.int8)
        cc_p = np.asarray(ez[f"{sn}__ConfCascade_Probe__CP_pred"], dtype=np.int8)
        er_f = np.asarray(ez["shared__early_reject_flag"], dtype=np.int8)
        for i, pid in enumerate(ids):
            lookup[pid] = (dss[i], int(lp_p[i]), int(cc_p[i]), int(er_f[i]))

    n = len(items)
    ref_ids: List[str] = []
    lp_arr = np.zeros(n, dtype=np.int8)
    cc_arr = np.zeros(n, dtype=np.int8)
    er_arr = np.zeros(n, dtype=np.int8)
    for i, rec in enumerate(items):
        pid = str(rec["id"])
        if pid not in lookup:
            raise KeyError(f"Public item ID {pid} not found in frozen reference prediction archives.")
        ref_ds, lp_v, cc_v, er_v = lookup[pid]
        if "dataset" in rec and str(rec["dataset"]) != ref_ds:
            raise ValueError(
                f"Frozen reference dataset mismatch for {pid}: item has {rec['dataset']!r}, archive has {ref_ds!r}"
            )
        ref_ids.append(pid)
        lp_arr[i] = lp_v
        cc_arr[i] = cc_v
        er_arr[i] = er_v

    return {
        "item_ids": np.array(ref_ids),
        "lp_preds": lp_arr,
        "cc_preds": cc_arr,
        "early_reject": er_arr,
    }


def score_tier0_and_route(
    embedding_2d: np.ndarray,
    bge_head: Dict[str, Any],
    cc: ConfCascade,
) -> Dict[str, np.ndarray]:
    """Run official Tier-0 BGE-M3 + LR scoring and 5-NN OOD-guarded routing."""
    emb = np.atleast_2d(np.asarray(embedding_2d, dtype=np.float32))
    if not np.all(np.isfinite(emb)):
        raise ValueError("Non-finite BGE-M3 embedding detected.")
    s0 = score_bge_lr_head(emb, bge_head)
    rt = cc.route(s0, emb)
    return {"s0": s0, **rt}


def score_confcascade_step(
    s0: np.ndarray,
    stage2_scores: np.ndarray,
    escalate_flag: np.ndarray,
    cc: ConfCascade,
    tau_cc_cp: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run official ConfCascade.score() and CP thresholding with finite-value validation."""
    s0_a = np.asarray(s0, dtype=np.float64).reshape(-1)
    s2_a = np.asarray(stage2_scores, dtype=np.float64).reshape(-1)
    esc_a = np.asarray(escalate_flag, dtype=np.int8).reshape(-1)
    if not (len(s0_a) == len(s2_a) == len(esc_a)):
        raise ValueError(f"Mismatched lengths: s0={len(s0_a)}, stage2={len(s2_a)}, escalate={len(esc_a)}")
    scores = cc.score(s0_a, s2_a, esc_a)
    if not np.all(np.isfinite(scores)):
        raise ValueError("Non-finite ConfCascade scores detected.")
    preds = apply_threshold(scores, float(tau_cc_cp))
    return scores, preds


def check_gpu_residency(model: Any, mode: str = "formal") -> Dict[str, Any]:
    """Verify no CPU/disk/meta offload occurred; raise RuntimeError in formal mode if offloaded."""
    offloaded: List[str] = []
    dmap = getattr(model, "hf_device_map", None)
    if isinstance(dmap, dict):
        for k, dev in dmap.items():
            sdev = str(dev).lower()
            if sdev in ("cpu", "disk", "meta"):
                offloaded.append(f"{k}:{dev}")
    if hasattr(model, "named_parameters"):
        for pname, p in model.named_parameters():
            dev_type = getattr(getattr(p, "device", None), "type", "")
            if dev_type in ("cpu", "meta"):
                offloaded.append(f"param:{pname}:{dev_type}")
                if len(offloaded) >= 8:
                    break
    ok = len(offloaded) == 0
    if not ok and mode == "formal":
        raise RuntimeError(
            f"Formal GPU residency check failed — detected CPU/disk/meta offload: {offloaded[:5]}. "
            "Formal timing requires BGE-M3 and the NF4 LLM fully resident on GPU."
        )
    return {"all_gpu_resident": ok, "offloaded_entries": offloaded}


def summarize_paired_rounds(
    items: List[Dict[str, Any]],
    r1_lp: Dict[str, np.ndarray],
    r2_lp: Dict[str, np.ndarray],
    r1_cc: Dict[str, np.ndarray],
    r2_cc: Dict[str, np.ndarray],
    backbone: str,
    mode: str = "formal",
    all_hash_verified: bool = True,
    input_manifest_verified: Optional[bool] = None,
    warmup_verified: bool = False,
    warmup_n: int = 0,
    peak_vram_gb: Optional[float] = None,
    frozen_ref: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Aggregate 2-round paired latency, routing rates, round consistency, and frozen reference parity.

    Explicitly separates protocol execution, input integrity, round-to-round determinism,
    frozen-reference comparison, and exact frozen-reference equality.
    """
    n = len(items)
    if n == 0:
        raise ValueError("items must be non-empty.")

    for tag, arr in [
        ("r1_lp.total_ms", r1_lp["total_ms"]),
        ("r2_lp.total_ms", r2_lp["total_ms"]),
        ("r1_cc.total_ms", r1_cc["total_ms"]),
        ("r2_cc.total_ms", r2_cc["total_ms"]),
        ("r1_lp.scores", r1_lp["scores"]),
        ("r2_lp.scores", r2_lp["scores"]),
        ("r1_cc.scores", r1_cc["scores"]),
        ("r2_cc.scores", r2_cc["scores"]),
    ]:
        if len(arr) != n:
            raise ValueError(f"{tag} length {len(arr)} != n_items {n}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values detected in {tag}")

    item_ids = [str(x["id"]) for x in items]
    unique_id_count = len(set(item_ids))
    unique_ids_ok = unique_id_count == n

    lp_ms = 0.5 * (np.asarray(r1_lp["total_ms"], dtype=np.float64) + np.asarray(r2_lp["total_ms"], dtype=np.float64))
    cc_ms = 0.5 * (np.asarray(r1_cc["total_ms"], dtype=np.float64) + np.asarray(r2_cc["total_ms"], dtype=np.float64))

    r1_lp_pr = np.asarray(r1_lp["preds"], dtype=np.int8)
    r2_lp_pr = np.asarray(r2_lp["preds"], dtype=np.int8)
    r1_cc_pr = np.asarray(r1_cc["preds"], dtype=np.int8)
    r2_cc_pr = np.asarray(r2_cc["preds"], dtype=np.int8)
    r1_er = np.asarray(r1_cc["early_reject"], dtype=np.int8)
    r2_er = np.asarray(r2_cc["early_reject"], dtype=np.int8)

    r2r_route_mis = int(np.sum(r1_er != r2_er))
    r2r_lp_pred_mis = int(np.sum(r1_lp_pr != r2_lp_pr))
    r2r_cc_pred_mis = int(np.sum(r1_cc_pr != r2_cc_pr))
    round_consistency_verified = bool(r2r_route_mis == 0 and r2r_lp_pred_mis == 0 and r2r_cc_pred_mis == 0)

    ds_arr = np.array([str(x["dataset"]) for x in items])
    unique_ds: List[str] = []
    for d in ds_arr:
        if d not in unique_ds:
            unique_ds.append(d)

    per_dataset: Dict[str, Dict[str, Any]] = {}
    for ds in unique_ds:
        idx = np.flatnonzero(ds_arr == ds)
        lpm = float(lp_ms[idx].mean())
        ccm = float(cc_ms[idx].mean())
        er_rate = float(r1_er[idx].mean())
        ood_rate = float(np.asarray(r1_cc["ood_flag"])[idx].mean())
        per_dataset[ds] = {
            "n_items": int(len(idx)),
            "lp_mean_ms": round(lpm, 3),
            "cc_mean_ms": round(ccm, 3),
            "early_reject_rate": round(er_rate, 4),
            "escalation_rate": round(1.0 - er_rate, 4),
            "ood_trigger_rate": round(ood_rate, 4),
            "measured_saving_pct": round(100.0 * (lpm - ccm) / lpm, 2) if lpm > 0 else 0.0,
            "speedup": round(lpm / ccm, 3) if ccm > 0 else 0.0,
        }

    overall_lp = float(lp_ms.mean())
    overall_cc = float(cc_ms.mean())
    overall_er = float(r1_er.mean())

    # Frozen reference comparison (actual observed discrepancies; never hardcoded or overridden)
    frozen_compared = False
    frozen_exact_match = False
    frozen_lp_mis: Optional[int] = None
    frozen_cc_mis: Optional[int] = None
    frozen_route_mis: Optional[int] = None
    r2_frozen_lp_mis: Optional[int] = None
    r2_frozen_cc_mis: Optional[int] = None
    r2_frozen_route_mis: Optional[int] = None
    if frozen_ref is not None:
        if "item_ids" in frozen_ref:
            ref_id_list = [str(x) for x in frozen_ref["item_ids"]]
            if ref_id_list != item_ids:
                raise ValueError("frozen_ref item_ids do not align with measured items order.")
        ref_lp = np.asarray(frozen_ref["lp_preds"], dtype=np.int8)
        ref_cc = np.asarray(frozen_ref["cc_preds"], dtype=np.int8)
        ref_er = np.asarray(frozen_ref["early_reject"], dtype=np.int8)
        if not (len(ref_lp) == len(ref_cc) == len(ref_er) == n):
            raise ValueError("frozen_ref array lengths do not match n_items.")
        frozen_lp_mis = int(np.sum(r1_lp_pr != ref_lp))
        frozen_cc_mis = int(np.sum(r1_cc_pr != ref_cc))
        frozen_route_mis = int(np.sum(r1_er != ref_er))
        r2_frozen_lp_mis = int(np.sum(r2_lp_pr != ref_lp))
        r2_frozen_cc_mis = int(np.sum(r2_cc_pr != ref_cc))
        r2_frozen_route_mis = int(np.sum(r2_er != ref_er))
        frozen_compared = True
        frozen_exact_match = bool(
            frozen_lp_mis == 0
            and frozen_cc_mis == 0
            and frozen_route_mis == 0
            and r2_frozen_lp_mis == 0
            and r2_frozen_cc_mis == 0
            and r2_frozen_route_mis == 0
        )

    manifest_ok = bool(all_hash_verified) if input_manifest_verified is None else bool(input_manifest_verified)
    input_integrity_verified = bool(all_hash_verified and unique_ids_ok and manifest_ok)
    expected_formal_datasets = ["Eval", "Temporal", "CrisisLexT26", "RumourEval2019_Reddit"]
    formal_ds_ok = (
        unique_ds == expected_formal_datasets
        and per_dataset["Eval"]["n_items"] == 564
        and per_dataset["Temporal"]["n_items"] == 329
        and per_dataset["CrisisLexT26"]["n_items"] == 180
        and per_dataset["RumourEval2019_Reddit"]["n_items"] == 180
    )
    protocol_completed = bool(
        mode == "formal"
        and n == 1253
        and unique_ids_ok
        and formal_ds_ok
        and warmup_verified
    )
    formal_paper_reproduction = bool(
        protocol_completed
        and input_integrity_verified
        and round_consistency_verified
        and frozen_compared
    )

    return {
        "backbone": backbone,
        "mode": mode,
        "formal_paper_reproduction": formal_paper_reproduction,
        "status": {
            "protocol_completed": protocol_completed,
            "input_integrity_verified": input_integrity_verified,
            "round_consistency_verified": round_consistency_verified,
            "frozen_reference_compared": frozen_compared,
            "frozen_reference_exact_match": frozen_exact_match,
        },
        "all_hash_verified": bool(all_hash_verified),
        "unique_item_ids": unique_id_count,
        "n_items": n,
        "warmup_items_excluded": int(warmup_n),
        "n_executions": n * 4,
        "rounds": 2,
        "overall": {
            "lp_mean_ms": round(overall_lp, 3),
            "cc_mean_ms": round(overall_cc, 3),
            "early_reject_rate": round(overall_er, 4),
            "escalation_rate": round(1.0 - overall_er, 4),
            "measured_saving_pct": round(100.0 * (overall_lp - overall_cc) / overall_lp, 2) if overall_lp > 0 else 0.0,
            "speedup": round(overall_lp / overall_cc, 3) if overall_cc > 0 else 0.0,
        },
        "per_dataset": per_dataset,
        "consistency": {
            "round_to_round_route_mismatches": r2r_route_mis,
            "round_to_round_lp_pred_mismatches": r2r_lp_pred_mis,
            "round_to_round_cc_pred_mismatches": r2r_cc_pred_mis,
            "frozen_lp_pred_mismatches": frozen_lp_mis,
            "frozen_cc_pred_mismatches": frozen_cc_mis,
            "frozen_route_mismatches": frozen_route_mis,
            "r2_frozen_lp_pred_mismatches": r2_frozen_lp_mis,
            "r2_frozen_cc_pred_mismatches": r2_frozen_cc_mis,
            "r2_frozen_route_mismatches": r2_frozen_route_mis,
            "all_finite": True,
        },
        "historical_reference_parity_disclosure": {
            "lp_pred_mismatches_total": "0/7518",
            "cc_pred_mismatches_total": "5/7518",
            "routing_mismatches_total": "18/7518",
            "unique_core_boundary_items": 3,
            "external_mismatches_total": 0,
            "note": "Paper-archived RTX 5060 Ti run disclosure only; live metrics above reflect actual run results.",
        },
        "peak_vram_gb": None if peak_vram_gb is None else round(float(peak_vram_gb), 3),
    }


def execute_paired_benchmark_rounds(
    items: List[Dict[str, Any]],
    warmup_items: List[Dict[str, Any]],
    run_lp_fn: Callable[[List[Dict[str, Any]]], Dict[str, np.ndarray]],
    run_cc_fn: Callable[[List[Dict[str, Any]]], Dict[str, np.ndarray]],
    backbone: str,
    mode: str,
    all_hash_verified: bool,
    input_manifest_verified: bool,
    warmup_verified: bool,
    frozen_ref: Optional[Dict[str, np.ndarray]] = None,
    get_peak_vram_gb: Optional[Callable[[], Optional[float]]] = None,
) -> Dict[str, Any]:
    """Execute exact historical warmup + alternating 2-round order and summarize with frozen reference parity.

    Exact execution order matching run_real_e2e_latency.py:
      Round 1: LP warmup -> LP measurement -> CC warmup -> CC measurement
      Round 2: CC warmup -> CC measurement -> LP warmup -> LP measurement
    Warmup items are checked for finiteness and excluded from timing, item count, and execution count.
    """
    def _check_warmup(res: Dict[str, np.ndarray], tag: str) -> None:
        if not np.all(np.isfinite(res["scores"])):
            raise ValueError(f"Non-finite values detected during {tag} warmup.")

    # Round 1: LP warmup -> LP measurement -> CC warmup -> CC measurement
    _check_warmup(run_lp_fn(warmup_items), "R1_LP")
    r1_lp = run_lp_fn(items)
    _check_warmup(run_cc_fn(warmup_items), "R1_CC")
    r1_cc = run_cc_fn(items)

    # Round 2: CC warmup -> CC measurement -> LP warmup -> LP measurement
    _check_warmup(run_cc_fn(warmup_items), "R2_CC")
    r2_cc = run_cc_fn(items)
    _check_warmup(run_lp_fn(warmup_items), "R2_LP")
    r2_lp = run_lp_fn(items)

    peak_gb = None if get_peak_vram_gb is None else get_peak_vram_gb()
    return summarize_paired_rounds(
        items=items,
        r1_lp=r1_lp,
        r2_lp=r2_lp,
        r1_cc=r1_cc,
        r2_cc=r2_cc,
        backbone=backbone,
        mode=mode,
        all_hash_verified=all_hash_verified,
        input_manifest_verified=input_manifest_verified,
        warmup_verified=warmup_verified,
        warmup_n=len(warmup_items),
        peak_vram_gb=peak_gb,
        frozen_ref=frozen_ref,
    )


def run_gpu_benchmark(args: argparse.Namespace) -> None:
    import torch
    from transformers import (
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for live GPU latency benchmarking.")
    if args.mode == "formal" and args.allow_unverified:
        raise ValueError("--allow-unverified is forbidden in --mode formal.")

    models_cfg = json.loads((REPO_ROOT / "configs/models.json").read_text(encoding="utf-8"))
    prompts = validate_prompts_config(json.loads((REPO_ROOT / "configs/prompts.json").read_text(encoding="utf-8")))
    loaded = load_model_bundle(args.model_bundle)
    if args.backbone != loaded["backbone"]:
        raise ValueError(f"--backbone {args.backbone} does not match bundle backbone {loaded['backbone']}.")

    if args.mode == "formal":
        if args.data_dir is None:
            raise ValueError("--data-dir (reconstructed local_data/) is required for --mode formal.")
        items, warmup_items, integrity = load_formal_stream_and_warmup(
            args.data_dir,
            public_data_dir=args.public_data_dir,
            protocol_path=args.protocol_config,
            allow_unverified=False,
        )
        all_ver = integrity["all_hash_verified"]
        manifest_ver = integrity["input_integrity_verified"]
        warmup_ver = integrity["warmup_verified"]
        frozen_ref = load_frozen_reference_predictions(items, args.backbone, predictions_dir=args.predictions_dir)
    else:
        if args.input_jsonl is None:
            raise ValueError("--input-jsonl is required for --mode debug.")
        items, all_ver = load_verified_records(args.input_jsonl, allow_unverified=args.allow_unverified)
        if args.max_items > 0:
            items = items[: args.max_items]
        warmup_items = items[: min(3, len(items))]
        manifest_ver = False
        warmup_ver = False
        frozen_ref = None
        if args.compare_frozen:
            frozen_ref = load_frozen_reference_predictions(items, args.backbone, predictions_dir=args.predictions_dir)

    bge_id = args.bge_model_path or models_cfg["encoder"]["model_id"]
    bge_rev = models_cfg["encoder"].get("revision")
    bge_kw: Dict[str, Any] = {"trust_remote_code": False}
    if bge_rev and not Path(bge_id).exists():
        bge_kw["revision"] = bge_rev
    bge_tok = AutoTokenizer.from_pretrained(bge_id, **bge_kw)
    bge_model = AutoModel.from_pretrained(bge_id, **bge_kw).eval().to(device="cuda:0", dtype=torch.bfloat16)

    bb_cfg = models_cfg["backbones"][args.backbone]
    llm_ref = args.llm_model_path or bb_cfg["model_id"]
    from scripts.run_inference import verify_model_config_sha256

    verify_model_config_sha256(
        model_ref=llm_ref,
        expected_sha256=bb_cfg.get("config_sha256"),
        backbone_name=args.backbone,
        revision=bb_cfg.get("hub_revision"),
        strict=(args.mode == "formal"),
    )

    qcfg = models_cfg["quantization"]
    bnb = BitsAndBytesConfig(
        load_in_4bit=bool(qcfg["load_in_4bit"]),
        bnb_4bit_quant_type=qcfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=bool(qcfg["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=getattr(torch, qcfg["bnb_4bit_compute_dtype"]),
    )
    chat_mode = bb_cfg["chat_mode"]
    # Explicit single-GPU device_map + dtype=torch.bfloat16 matching frozen BackboneEngine
    if bb_cfg["model_class"] == "AutoModelForImageTextToText":
        proc = AutoProcessor.from_pretrained(llm_ref, trust_remote_code=False)
        llm_tok = proc.tokenizer
        llm = AutoModelForImageTextToText.from_pretrained(
            llm_ref,
            quantization_config=bnb,
            device_map={"": "cuda:0"},
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=False,
        ).eval()
    else:
        llm_tok = AutoTokenizer.from_pretrained(llm_ref, trust_remote_code=False)
        llm = AutoModelForCausalLM.from_pretrained(
            llm_ref,
            quantization_config=bnb,
            device_map={"": "cuda:0"},
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=False,
        ).eval()

    yes_ids = llm_tok.encode("yes", add_special_tokens=False)
    no_ids = llm_tok.encode("no", add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1 or yes_ids[0] != int(bb_cfg["expected_yes_id"]) or no_ids[0] != int(bb_cfg["expected_no_id"]):
        raise RuntimeError(
            f"{args.backbone}: tokenizer yes/no IDs ({yes_ids}, {no_ids}) != expected "
            f"({bb_cfg['expected_yes_id']}, {bb_cfg['expected_no_id']})"
        )

    check_gpu_residency(bge_model, mode=args.mode)
    check_gpu_residency(llm, mode=args.mode)

    lp: LayerProbe = loaded["layerprobe"]
    cc: ConfCascade = loaded["confcascade"]
    bge_head = loaded["bge_head"]
    tau_lp_nom = loaded["tau_lp_nom"]
    tau_cc_cp = loaded["tau_cc_cp"]
    sel_layer = int(lp.layer)
    force_fp32 = bb_cfg.get("hidden_state_dtype") == "float32"

    def encode_and_probe(rec: Dict[str, Any]) -> float:
        user = prompts["direct_prompt"].format(text=build_displayed_item(rec))
        if chat_mode == "gemma3_user_merge":
            msgs = [{"role": "user", "content": prompts["system_binary"] + "\n\n" + user}]
            rendered = llm_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        elif chat_mode == "qwen3_no_think":
            msgs = [{"role": "system", "content": prompts["system_binary"]}, {"role": "user", "content": user}]
            rendered = llm_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        else:
            msgs = [{"role": "system", "content": prompts["system_binary"]}, {"role": "user", "content": user}]
            rendered = llm_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = llm_tok(rendered, return_tensors="pt", add_special_tokens=False)
        if enc["input_ids"].shape[-1] > 4096:
            ids = enc["input_ids"]
            enc["input_ids"] = torch.cat([ids[:, :3584], ids[:, -512:]], dim=1)
            enc["attention_mask"] = torch.ones_like(enc["input_ids"])
        enc = enc.to("cuda:0")
        out = llm(**enc, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[sel_layer][0, -1]
        h = h.to(torch.float32) if force_fp32 else h.to(torch.float16).float()
        vec = h.cpu().numpy()[None, :]
        if not np.all(np.isfinite(vec)):
            raise ValueError("Non-finite hidden state encountered during GPU latency run.")
        return float(lp.score(vec)[0])

    def run_lp_pass(batch: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
        n = len(batch)
        ms = np.zeros(n, dtype=np.float64)
        sc = np.zeros(n, dtype=np.float64)
        pr = np.zeros(n, dtype=np.int8)
        for i, rec in enumerate(batch):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            s_lp = encode_and_probe(rec)
            pred = int(apply_threshold(np.array([s_lp]), tau_lp_nom)[0])
            torch.cuda.synchronize()
            ms[i] = (time.perf_counter() - t0) * 1000.0
            sc[i] = s_lp
            pr[i] = pred
        return {"total_ms": ms, "scores": sc, "preds": pr}

    def run_cc_pass(batch: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
        n = len(batch)
        ms = np.zeros(n, dtype=np.float64)
        sc = np.zeros(n, dtype=np.float64)
        pr = np.zeros(n, dtype=np.int8)
        er = np.zeros(n, dtype=np.int8)
        ood = np.zeros(n, dtype=np.int8)
        for i, rec in enumerate(batch):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            bt = build_baseline_text(rec)
            enc_b = bge_tok([bt], padding=True, truncation=True, max_length=8192, return_tensors="pt").to("cuda:0")
            emb = torch.nn.functional.normalize(bge_model(**enc_b).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy()
            rt = score_tier0_and_route(emb, bge_head, cc)
            esc_flag = int(rt["escalate_flag"][0])
            s2 = encode_and_probe(rec) if esc_flag == 1 else 0.0
            s_cc, p_cc = score_confcascade_step(rt["s0"], np.array([s2]), rt["escalate_flag"], cc, tau_cc_cp)
            torch.cuda.synchronize()
            ms[i] = (time.perf_counter() - t0) * 1000.0
            sc[i] = float(s_cc[0])
            pr[i] = int(p_cc[0])
            er[i] = int(rt["early_reject_flag"][0])
            ood[i] = int(rt["ood_flag"][0])
        return {"total_ms": ms, "scores": sc, "preds": pr, "early_reject": er, "ood_flag": ood}

    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        summary = execute_paired_benchmark_rounds(
            items=items,
            warmup_items=warmup_items,
            run_lp_fn=run_lp_pass,
            run_cc_fn=run_cc_pass,
            backbone=args.backbone,
            mode=args.mode,
            all_hash_verified=all_ver,
            input_manifest_verified=manifest_ver,
            warmup_verified=warmup_ver,
            frozen_ref=frozen_ref,
            get_peak_vram_gb=lambda: torch.cuda.max_memory_allocated() / (1024 ** 3),
        )

    print(json.dumps(summary, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Live single-stream E2E GPU latency benchmark.")
    ap.add_argument("--mode", choices=["formal", "debug"], default="formal", help="'formal' = full 1,253-item paper protocol; 'debug' = single-JSONL test.")
    ap.add_argument("--backbone", type=str, required=True, help="Backbone name (e.g., Qwen2.5-7B).")
    ap.add_argument("--model-bundle", type=Path, required=True, help="Fitted JSON bundle from scripts/fit.py (requires sibling .ood.npz).")
    ap.add_argument("--data-dir", type=Path, default=None, help="Reconstructed local_data/ root (required for --mode formal).")
    ap.add_argument("--public-data-dir", type=Path, default=DEFAULT_PUBLIC_DATA_DIR, help="Repository public dehydrated data/ directory for manifest verification.")
    ap.add_argument("--protocol-config", type=Path, default=DEFAULT_PROTOCOL_PATH, help="Formal latency protocol JSON configuration.")
    ap.add_argument("--predictions-dir", type=Path, default=DEFAULT_PREDICTIONS_DIR, help="Public frozen prediction archives directory.")
    ap.add_argument("--llm-model-path", type=str, default=None, help="Optional local LLM directory overriding configs/models.json model_id.")
    ap.add_argument("--bge-model-path", type=str, default=None, help="Optional local BGE-M3 directory overriding configs/models.json encoder.model_id.")
    ap.add_argument("--input-jsonl", type=Path, default=None, help="Single reconstructed JSONL file (required for --mode debug).")
    ap.add_argument("--max-items", type=int, default=0, help="Debug-mode item cap (0 = all items in --input-jsonl).")
    ap.add_argument("--allow-unverified", action="store_true", help="Debug-only: allow hash-unverified texts (never formal).")
    ap.add_argument("--compare-frozen", action="store_true", help="Debug-only: optionally compare against public frozen predictions by ID.")
    ap.add_argument("--out-json", type=Path, default=None)
    run_gpu_benchmark(ap.parse_args())


if __name__ == "__main__":
    main()
