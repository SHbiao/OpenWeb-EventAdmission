"""Nested supervision-scaling validation, 3-seed aggregation, and protocol-isolation helpers."""
from __future__ import annotations

import csv
import pathlib
from typing import Any

import numpy as np


def validate_nested_subset_manifest(manifest_path: pathlib.Path, expected_sizes: tuple[int, ...] = (64, 128, 256, 513)) -> dict[str, Any]:
    """Verify strict nesting D_64 ⊂ D_128 ⊂ D_256 ⊂ D_513 per seed with zero duplicates."""
    by_seed_size: dict[tuple[int, int], list[str]] = {}
    with manifest_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_seed_size.setdefault((int(r["seed"]), int(r["target_size"])), []).append(r["public_id"])

    seeds = sorted({s for s, _ in by_seed_size})
    assert len(seeds) >= 1, "Empty subset manifest"
    for sd in seeds:
        prev: set[str] = set()
        for sz in expected_sizes:
            ids = by_seed_size[(sd, sz)]
            s_ids = set(ids)
            assert len(ids) == sz and len(s_ids) == sz, f"Size/uniqueness violation seed={sd}, N={sz}"
            assert prev.issubset(s_ids), f"Nesting violation seed={sd} at N={sz}"
            prev = s_ids
    return {"seeds": seeds, "sizes": list(expected_sizes), "strictly_nested": True}


def aggregate_three_seed_metrics(per_seed_values: list[float]) -> tuple[float, float]:
    """Compute exact 3-seed mean and population/sample SD (ddof=0 matches reported summary)."""
    arr = np.asarray(per_seed_values, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Seed metric values must be non-empty and finite")
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


def verify_protocol_isolation(model_protocol_a: str, model_protocol_b: str) -> None:
    """Guard against mixing original-protocol and supervision-scaling-protocol scores in paired tests."""
    if model_protocol_a != model_protocol_b:
        raise ValueError(f"Protocol mismatch: cannot pair {model_protocol_a!r} with {model_protocol_b!r}")
