#!/usr/bin/env python3
"""CPU-only evaluation & verification for fine-tuned supervised encoder predictions.

Recomputes all per-seed (48 rows) and 3-seed summary (16 rows) metrics directly
from ``results/predictions/supervised_encoder_predictions.npz`` and checks exact
agreement against ``results/supervised_encoder_per_seed.csv`` and
``results/supervised_encoder_results.csv``.
"""
from __future__ import annotations

import argparse
import csv
import math
import pathlib
import sys
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import compute_complete_stream_metrics

MODELS = [
    ("DeBERTa-v3-base-FT", "DeBERTa_v3_base_FT"),
    ("RoBERTa-base-FT", "RoBERTa_base_FT"),
]
DATASETS = [
    ("Eval", "eval"),
    ("Temporal", "temporal"),
    ("CrisisLexT26", "crisislext26"),
    ("RumourEval2019_Reddit", "rumoureval_reddit"),
]
SEEDS = [20260928, 20260929, 20260930]
CALIBRATIONS = ["Nominal", "CP"]


def compute_all_tables(npz_path: pathlib.Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = np.load(npz_path, allow_pickle=False)
    per_seed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for model_name, model_key in MODELS:
        for ds_name, ds_key in DATASETS:
            y = np.asarray(data[f"{ds_key}__y"], dtype=int)
            for cal in CALIBRATIONS:
                seed_metrics: list[dict[str, float]] = []
                for seed in SEEDS:
                    scores = np.asarray(data[f"{ds_key}__{model_key}__s{seed}__score"], dtype=np.float64)
                    preds = np.asarray(data[f"{ds_key}__{model_key}__s{seed}__{cal}_pred"], dtype=int)
                    m = compute_complete_stream_metrics(y_true=y, y_pred=preds, scores=scores)
                    row = {
                        "model": model_name,
                        "dataset": ds_name,
                        "calibration": cal,
                        "seed": seed,
                        "TP": int(m["TP"]),
                        "FP": int(m["FP"]),
                        "TN": int(m["TN"]),
                        "FN": int(m["FN"]),
                        "Retention": float(m["Retention"]),
                        "FPR": float(m["FPR"]),
                        "Precision": float(m["Precision"]),
                        "F1": float(m["F1"]),
                        "AUROC": float(m["AUROC"]),
                        "PR_AUC": float(m["PR_AUC"]),
                        "pAUC_std": float(m["pAUC_std"]),
                        "Coverage": float(m["overall_score_coverage"]),
                    }
                    per_seed_rows.append(row)
                    seed_metrics.append(row)

                fpr_le_20 = sum(1 for r in seed_metrics if r["FPR"] <= 0.20)
                srow: dict[str, Any] = {
                    "model": model_name,
                    "dataset": ds_name,
                    "calibration": cal,
                    "n_seeds": len(SEEDS),
                    "fpr_le_20_seeds": f"{fpr_le_20}/{len(SEEDS)}",
                }
                for col in ["Retention", "FPR", "Precision", "F1", "AUROC", "PR_AUC", "pAUC_std"]:
                    vals = np.array([r[col] for r in seed_metrics], dtype=np.float64)
                    srow[f"{col}_mean"] = float(np.mean(vals))
                    srow[f"{col}_std"] = float(np.std(vals, ddof=1))
                srow["Coverage_mean"] = float(np.mean([r["Coverage"] for r in seed_metrics]))
                summary_rows.append(srow)

    return per_seed_rows, summary_rows


def _load_csv_rows(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify_against_csvs(
    npz_path: pathlib.Path,
    summary_csv: pathlib.Path,
    per_seed_csv: pathlib.Path,
    tol: float = 1e-5,
) -> dict[str, Any]:
    per_seed_rows, summary_rows = compute_all_tables(npz_path)
    ref_summary = _load_csv_rows(summary_csv)
    ref_per_seed = _load_csv_rows(per_seed_csv)

    if len(summary_rows) != len(ref_summary):
        raise ValueError(f"Summary row count mismatch: {len(summary_rows)} vs {len(ref_summary)}")
    if len(per_seed_rows) != len(ref_per_seed):
        raise ValueError(f"Per-seed row count mismatch: {len(per_seed_rows)} vs {len(ref_per_seed)}")

    max_summary_diff = 0.0
    summary_checks = 0
    for comp, ref in zip(summary_rows, ref_summary):
        for k in ["model", "dataset", "calibration", "fpr_le_20_seeds"]:
            if str(comp[k]) != str(ref[k]):
                raise ValueError(f"Summary mismatch on {k}: {comp[k]} vs {ref[k]}")
        for k, v in comp.items():
            if isinstance(v, float):
                diff = abs(v - float(ref[k]))
                max_summary_diff = max(max_summary_diff, diff)
                summary_checks += 1
                if not math.isfinite(diff) or diff > tol:
                    raise ValueError(f"Summary metric {k} diff={diff} > {tol} ({comp['model']}/{comp['dataset']})")

    ref_seed_map = {
        (r["model"], r["dataset"], r["calibration"], str(r["seed"])): r
        for r in ref_per_seed
    }
    max_seed_diff = 0.0
    seed_checks = 0
    for comp in per_seed_rows:
        key = (str(comp["model"]), str(comp["dataset"]), str(comp["calibration"]), str(comp["seed"]))
        if key not in ref_seed_map:
            raise ValueError(f"Per-seed key missing from reference CSV: {key}")
        ref = ref_seed_map[key]
        for k in ["TP", "FP", "TN", "FN"]:
            if str(comp[k]) != str(ref[k]):
                raise ValueError(f"Per-seed mismatch on {k} for {key}: {comp[k]} vs {ref[k]}")
        for k, v in comp.items():
            if isinstance(v, float):
                diff = abs(v - float(ref[k]))
                max_seed_diff = max(max_seed_diff, diff)
                seed_checks += 1
                if not math.isfinite(diff) or diff > tol:
                    raise ValueError(f"Per-seed metric {k} diff={diff} > {tol} ({key})")

    return {
        "summary_rows": len(summary_rows),
        "summary_metric_checks": summary_checks,
        "summary_max_abs_diff": max_summary_diff,
        "per_seed_rows": len(per_seed_rows),
        "per_seed_metric_checks": seed_checks,
        "per_seed_max_abs_diff": max_seed_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify supervised encoder metrics from frozen NPZ predictions.")
    parser.add_argument(
        "--predictions",
        type=pathlib.Path,
        default=REPO_ROOT / "results" / "predictions" / "supervised_encoder_predictions.npz",
    )
    parser.add_argument(
        "--summary-csv",
        type=pathlib.Path,
        default=REPO_ROOT / "results" / "supervised_encoder_results.csv",
    )
    parser.add_argument(
        "--per-seed-csv",
        type=pathlib.Path,
        default=REPO_ROOT / "results" / "supervised_encoder_per_seed.csv",
    )
    args = parser.parse_args()

    res = verify_against_csvs(args.predictions, args.summary_csv, args.per_seed_csv)
    print(
        f"Verified {res['summary_rows']} summary rows ({res['summary_metric_checks']} checks, "
        f"max_diff={res['summary_max_abs_diff']:.2e}) and {res['per_seed_rows']} per-seed rows "
        f"({res['per_seed_metric_checks']} checks, max_diff={res['per_seed_max_abs_diff']:.2e})."
    )


if __name__ == "__main__":
    main()
