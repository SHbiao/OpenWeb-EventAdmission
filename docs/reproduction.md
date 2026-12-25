# Reproduction Guide (Levels A, B, and C)

This guide maps each reproducibility tier directly to the concrete CLI commands implemented in this repository and clearly separates verified CPU execution from unexecuted (`NOT RUN`) feature/GPU tiers.

## Level A — Frozen-Prediction & Scalar-Score CPU Reproduction (`PASS`, Verified)

- **Required inputs:** Public files shipped inside this repository (`data/`, `configs/`, `results/predictions/*.npz`, `results/ins_*/*.npz`, `results/ins_*/*.csv`).
- **External assets required:** None.
- **Hardware / environment:** Standard CPU machine, Python >= 3.10, `pip install -r requirements.txt`.
- **Commands:**
  ```bash
  # Unit & logic test suite
  pytest -q

  # Core & external complete-stream metrics + 7,518-decision cascade ablations
  python scripts/reproduce.py --from-predictions
  python scripts/reproduce_cascade_ablations.py

  # Full INS V3.2 Level-A recomputation (fast mode, ~5s):
  #   - 1,944-item Gold counts & text=null integrity
  #   - 96/96 supervision-scaling CP summary rows (6 models x 4 sizes x 4 cohorts)
  #   - 240 Protocol-A offline routing points & 80 Protocol-B online budget-drift points
  #   - 16/16 pairwise Fix/Break/Net/Jaccard complementarity rows
  #   - 60/60 recorded-route Figure 5 replay groups (DEV Fit OOF combiner + DEV Cal CP calibration) & 4 CP Pareto frontiers
  #   - GPU batching ratios (BS=8, BS=16, Peak) & 4 OOM status guards
  #   - 80/80 unrounded Holm step-down adjustments (empirical & plus-one sensitivity) + live CrisisLexT26 N=513 check
  python scripts/reproduce_ins_v3.py

  # Full 80-row x 10,000 paired bootstrap recomputation from raw predictions (~2-3 min CPU)
  python scripts/reproduce_ins_v3.py --full-bootstrap
  ```
- **What Level A does NOT re-execute:** Raw LLM prefill/decoding, neural encoder weight optimization, or live GPU wall-clock timing.

## Level B — Feature-Level Refitting (`NOT RUN` During Release Freeze)

- **Required inputs:** Hydrated `dev_fit.jsonl` / `dev_cal.jsonl` texts plus regenerated `BGE-M3` embeddings and frozen LLM layer hidden states (7 candidate layers spanning 50%–100% depth across 6 LLMs, cast to `float32` on `Gemma3-12B`).
- **Why omitted from public archive:** High-dimensional per-item neural activations are derived from non-redistributable third-party social texts and exceed lightweight archival size limits.
- **Concrete CLI entry point:**
  ```bash
  python scripts/fit.py       --hidden-states-dir <PATH_TO_REGENERATED_HS_DIR>       --bge-embeddings-dir <PATH_TO_REGENERATED_BGE_DIR>       --output-dir <OUTPUT_PACK_DIR>
  ```
- **Status:** Calibration, fusion, routing, and probe modules are verified by unit tests (`tests/test_calibration.py`, `tests/test_ins_v3_study.py`); end-to-end refitting from regenerated hidden states was **not** re-run during this CPU release freeze (`NOT RUN`).

## Level C — Full End-to-End Text Hydration, Fine-Tuning, LLM Inference & GPU Timing (`NOT RUN` During Release Freeze)

- **Required inputs:**
  1. Hydrated Bluesky/Twitter core texts and upstream `CrisisLexT26` / `RumourEval 2019` Reddit corpora verified against each JSONL item's `text_sha256`.
  2. Pinned open-weights models listed in `configs/models.json` and `configs/supervised_encoder_config.json`.
- **Hardware:** NVIDIA GPU with >= 16 GB VRAM (original measurements used one RTX 5060 Ti 16 GB, CUDA-synchronized, 72% VRAM cap without CPU offloading).
- **Concrete CLI entry points:**
  ```bash
  # 1. Verify hydrated texts against canonical SHA-256 digests
  python scripts/prepare_data.py --hydrated-dir <HYDRATED_JSONL_DIR> --verify-only

  # 2. Run frozen LLM prefill / extraction & hidden-state capture
  python scripts/run_inference.py --model Qwen2.5-7B --input <HYDRATED_JSONL> --output-dir <OUT_DIR>

  # 3. Fine-tune compact encoders (RoBERTa-base bf16, DeBERTa-v3-base fp32)
  python scripts/train_supervised_encoder.py --model DeBERTa-v3-base-FT --data-dir <HYDRATED_DIR> --output-dir <ENC_OUT>

  # 4. Run CUDA-synchronized single-stream latency benchmark
  python scripts/benchmark_latency.py --mode formal --hydrated-dir <HYDRATED_DIR> --output-dir <LAT_OUT>
  ```
- **Status:** Original GPU training, 30,072 full-decision single-stream runs, live single-checkpoint hybrid timings, and unbucketed GPU batching runs are archived verbatim in `results/ins_systems_latency/`. Fresh GPU re-execution was **not** performed during this CPU release freeze (`NOT RUN`), and optional full fine-tuning of 568M-parameter `BGE-M3-FT` exceeded our 16 GB FP32 memory cap (`NOT RUN`).


## INS V3.2 Protocol Correction Note

- **Online `OOD-aware Score` tier offset:** Frozen solely on `DEV Cal` (`C_cal = max(s_cal) - min(s_cal) + 110.0 = 123.064366`), ensuring identical single-item, batched, and shuffled online execution. Pre-fix V3.1 routing CSVs are archived under `results/ins_selective_routing/pre_fix_v3_1_archive/` and exact row diffs in `results/ins_selective_routing/p0_1_routing_correction_diff.json`.
- **Online `Random` baseline:** Evaluated via independent per-item `Bernoulli(b)` sampling across 5 seeds.
- **Full 14-point budget grid:** `{0%, 5%, 10%, 15%, 20%, 25%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100%}` verified across all 672 Protocol A and 672 Protocol B rows in `scripts/reproduce_ins_v3.py`.
