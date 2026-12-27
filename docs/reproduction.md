# Reproduction Guide (Levels A, B, and C)

This guide maps each reproducibility tier directly to the concrete CLI commands implemented in this repository and separates verified CPU reproduction from GPU-dependent training and inference tiers.

## Level A — Frozen-Prediction & Scalar-Score CPU Reproduction (Verified)

- **Required inputs:** Public files shipped inside this repository (`data/`, `configs/`, `results/predictions/*.npz`, `results/ins_*/*.npz`, `results/ins_*/*.csv`, `results/qlora_study/*`).
- **External assets required:** None.
- **Hardware / environment:** Standard CPU machine, Python >= 3.10, `pip install -r requirements.txt`.
- **Commands:**
  ```bash
  # Unit & logic test suite (complete-stream metrics, calibration, routing invariance, strict QLoRA budgets)
  pytest -q

  # Core & external complete-stream metrics + 7,518-decision cascade ablations
  python scripts/reproduce.py --from-predictions
  python scripts/reproduce_cascade_ablations.py

  # Supervision-scaling, selective-routing, complementarity, and hardware replay (fast mode, ~5s):
  #   - 1,944-item Gold counts & text=null integrity
  #   - 96/96 supervision-scaling CP summary rows (6 model families x 4 sizes x 4 cohorts)
  #   - 672 Protocol-A offline routing rows & 672 Protocol-B online budget-drift rows (14-point grid)
  #   - Single-item, batched, and shuffled online routing invariance checks
  #   - 16/16 pairwise Fix/Break/Net/Jaccard complementarity rows
  #   - 60/60 recorded-route Figure 5 replay groups (DEV Fit OOF combiner + DEV Cal CP calibration) & 4 CP Pareto frontiers
  #   - Co-resident GPU batching ratios (BS=8, BS=16, Peak) & 4 OOM status guards
  #   - 80/80 unrounded Holm-Bonferroni step-down adjustments (empirical & plus-one sensitivity)
  python scripts/reproduce_ins_v3.py

  # Full 80-row x 10,000 paired bootstrap recomputation from raw predictions (~2-3 min CPU)
  python scripts/reproduce_ins_v3.py --full-bootstrap

  # Controlled QLoRA & unified GPU audit (fast mode, ~2s):
  #   - 12/12 strict per-(N, seed) supervision-budget, nested-subset & exact CV-grid checks (union == N, total == N + 178)
  #   - 96/96 QLoRA & 96/96 matched-N Direct DEV Cal threshold replay, stored binary-decision parity (0 flips), and 3-seed summaries
  #   - 48/48 dedicated QLoRA unrounded Holm-Bonferroni adjustments (empirical & plus-one sensitivity)
  #   - Programmatic recomputation of all unified 4-model GPU BS=1 means/quantiles/ratios from raw timings_*.npz,
  #     batching throughput arithmetic, OOM status, and 1,253-item LayerProbe parity bounds
  python scripts/reproduce_qlora_study.py

  # Full 48-row x 10,000 QLoRA paired bootstrap recomputation from raw predictions (~30s CPU)
  python scripts/reproduce_qlora_study.py --full-bootstrap
  ```
- **What Level A does NOT re-execute:** Raw LLM prefill/decoding, neural encoder or QLoRA weight optimization, or live GPU wall-clock timing.

## Level B — Feature-Level Refitting (`NOT RUN` During CPU Release Verification)

- **Required inputs:** Hydrated `dev_fit.jsonl` / `dev_cal.jsonl` texts plus regenerated `BGE-M3` embeddings and frozen LLM layer hidden states (7 candidate layers spanning 50%–100% depth across 6 LLMs, cast to `float32` on `Gemma3-12B`).
- **Why omitted from public archive:** High-dimensional per-item neural activations are derived from non-redistributable third-party social texts and exceed lightweight archival size limits.
- **Concrete CLI entry point:**
  ```bash
  python scripts/fit.py \
      --hidden-states-dir <PATH_TO_REGENERATED_HS_DIR> \
      --bge-embeddings-dir <PATH_TO_REGENERATED_BGE_DIR> \
      --output-dir <OUTPUT_PACK_DIR>
  ```
- **Status:** Calibration, fusion, routing, and probe modules are verified by unit tests (`tests/test_calibration.py`, `tests/test_ins_v3_study.py`, `tests/test_qlora_study.py`); end-to-end refitting from regenerated hidden states was not re-executed in CPU verification (`NOT RUN`).

## Level C — Full End-to-End Text Hydration, Fine-Tuning, QLoRA, LLM Inference & GPU Timing

- **Required inputs:**
  1. Hydrated Bluesky/Twitter core texts and upstream `CrisisLexT26` / `RumourEval 2019` Reddit corpora verified against each JSONL item's `text_sha256`.
  2. Pinned open-weights models listed in `configs/models.json` and `configs/supervised_encoder_config.json`.
- **Hardware:** NVIDIA GPU with >= 16 GiB VRAM (reported measurements used one RTX 5060 Ti 16 GiB, CUDA-synchronized, 72% memory cap without CPU offloading; all memory figures reported in binary `GiB = bytes / 1024^3`).
- **Concrete CLI entry points:**
  ```bash
  # 1. Verify hydrated texts against canonical SHA-256 digests
  python scripts/prepare_data.py --hydrated-dir <HYDRATED_JSONL_DIR> --verify-only

  # 2. Run frozen LLM prefill / extraction & hidden-state capture
  python scripts/run_inference.py --model Qwen2.5-7B --input <HYDRATED_JSONL> --output-dir <OUT_DIR>

  # 3. Fine-tune compact encoders (RoBERTa-base bf16, DeBERTa-v3-base fp32)
  python scripts/train_supervised_encoder.py --model DeBERTa-v3-base-FT --data-dir <HYDRATED_DIR> --output-dir <ENC_OUT>

  # 4. Run strict per-(N, seed) 4-bit QLoRA 3-fold StratifiedGroupKFold inner-CV and training
  python scripts/train_qlora_strict_cv.py --hydrated-data-dir <HYDRATED_DIR> --output-dir <QLORA_OUT>

  # 5. Run CUDA-synchronized single-stream latency benchmark (6-LLM cascades)
  python scripts/benchmark_latency.py --mode formal --hydrated-dir <HYDRATED_DIR> --output-dir <LAT_OUT>

  # 6. Run unified standalone 4-model single-GPU benchmark (isolated subprocesses, BS=1 & unbucketed BS=1/8/16)
  python scripts/benchmark_unified_4model_gpu.py \
      --hydrated-data-dir <HYDRATED_DIR> \
      --roberta-ckpt <ROBERTA_CKPT> \
      --deberta-ckpt <DEBERTA_CKPT> \
      --qlora-adapter <QLORA_ADAPTER> \
      --probe-bundle <PROBE_BUNDLE> \
      --output-dir <UNIFIED_GPU_OUT>
  ```
- **Status:** Original GPU training, 30,072 full-decision single-stream runs, live single-checkpoint hybrid timings, co-resident GPU batching runs, and unified standalone 4-model GPU benchmarks (plus the 1,253-item `Qwen2.5-7B LayerProbe` parity audit) are archived verbatim in `results/ins_systems_latency/` and `results/qlora_study/`. Optional full fine-tuning of 568M-parameter `BGE-M3-FT` exceeded our 16 GiB FP32 memory cap (`NOT RUN`).

## Online Routing Protocol Details

- **Online `OOD-aware Score` tier offset:** Frozen solely on `DEV Cal` (`C_cal = max(s_cal) - min(s_cal) + 110.0 = 123.064366`), guaranteeing identical item-by-item online execution under single-item, batched, and shuffled stream orderings.
- **Online `Random` baseline:** Evaluated via independent per-item `Bernoulli(b)` sampling across 5 seeds.
- **Full 14-point budget grid:** `{0%, 5%, 10%, 15%, 20%, 25%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100%}` verified across all 672 Protocol A and 672 Protocol B rows in `scripts/reproduce_ins_v3.py`.
