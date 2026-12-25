"""GPU batching throughput ratio calculations and strict OOM-status guard."""
from __future__ import annotations

from typing import Any


def extract_valid_throughput(row: dict[str, Any]) -> float | None:
    """Return items/s ONLY for PASS rows; strictly forbid converting OOM/NOT_RUN rows into numeric throughput."""
    status = str(row.get("status", "")).strip().upper()
    if status != "PASS":
        return None
    val = float(row["items_per_sec"])
    if val <= 0.0:
        raise ValueError(f"PASS row has non-positive throughput: {row}")
    return val


def compute_batching_speedup_ratios(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Compute matched-batch (BS=8, BS=16) and peak-measured (BS=8 compact vs BS=16 hybrid) ratios."""
    lookup: dict[tuple[str, int], float] = {}
    for r in rows:
        t = extract_valid_throughput(r)
        if t is not None:
            lookup[(str(r["model"]), int(r["batch_size"]))] = t

    rob = "RoBERTa-base-FT"
    deb = "DeBERTa-v3-base-FT"
    hyb = "Hybrid RoBERTa-FT -> Qwen2.5-7B LP (b=25%)"
    return {
        "BS8_DeB_over_Hyb": lookup[(deb, 8)] / lookup[(hyb, 8)],
        "BS8_RoB_over_Hyb": lookup[(rob, 8)] / lookup[(hyb, 8)],
        "BS16_DeB_over_Hyb": lookup[(deb, 16)] / lookup[(hyb, 16)],
        "BS16_RoB_over_Hyb": lookup[(rob, 16)] / lookup[(hyb, 16)],
        "Peak_DeB8_over_Hyb16": lookup[(deb, 8)] / lookup[(hyb, 16)],
        "Peak_RoB8_over_Hyb16": lookup[(rob, 8)] / lookup[(hyb, 16)],
    }
