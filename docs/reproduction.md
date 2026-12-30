# Reproduction Guide (Levels A, B, and C)

This guide maps each reproducibility tier directly to the concrete CLI flags, input files, and output handoffs implemented in this repository, and explicitly separates **verified CPU recomputation (Level A)**, **automated CLI/bundle interface regression tests**, and **unexecuted GPU tiers (`NOT RUN`)**.

## Verification Scope Summary

| Tier / Check | Scope | Execution Status in Current Release |
|---|---|---|
| **Level A (CPU)** | Frozen predictions, scalar scores, complete-stream tables, cascade ablations, 14-point offline/online routing & invariance, complementarity, strict QLoRA budgets, 96 QLoRA + 96 matched-$N$ Direct replays, fixed 242-budget (`64/178` vs. `180/62`) replay & Holm adjustments, paired `>512`-token long-post isolation parity, expanded `Eval` 564/314/291 stability, non-Qwen `N=64` check, raw `timings_*.npz` arithmetic, 1,253-item `LayerProbe` parity bounds | **Verified on CPU** |
| **CLI & Bundle Interfaces** | `argparse` flags for all Level-B/C scripts, `fit.py` JSON vs. legacy `.npz` probe-bundle score parity fixture, strict `admission_label` + SHA-256 rejection tests across all 3 data loaders, per-seed encoder checkpoint/tokenizer save helper, QLoRA `CAUSAL_LM` adapter handoff validator, `benchmark_latency.py` bundle/manifest checks | **Verified via automated unit & fixture tests (`pytest -q`)** |
| **Level B (Feature Refit)** | End-to-end refitting of `LayerProbe` / `ConfCascade` from regenerated high-dimensional hidden states and embeddings | **`NOT RUN`** (hydrated social texts & hidden states omitted from public archive) |
| **Level C (Live GPU)** | Text hydration, live LLM prefill/extraction, compact encoder fine-tuning, 4-bit QLoRA training, and live CUDA timing benchmarks (including `benchmark_long_post_isolation.py`) | **`NOT RUN`** in CPU release verification (original GPU outputs archived verbatim in `results/`); optional `BGE-M3-FT` full FP32 fine-tuning exceeded our 65% (`10.35 GiB`) host VRAM safety cap (`NOT RUN`) |

---

## Level A — Frozen-Prediction & Scalar-Score CPU Reproduction (Verified)

- **Required inputs:** Public files shipped inside this repository (`data/`, `configs/`, `results/predictions/*.npz`, `results/ins_*/*.npz`, `results/ins_*/*.csv`, `results/qlora_study/*`).
- **External assets required:** None.
- **Hardware / environment:** Standard CPU machine, Python >= 3.10, `pip install -r requirements.txt`.
- **Commands:**
  ```bash
  # Unit, logic, CLI, and probe/adapter interface regression tests
  pytest -q

  # Core & external complete-stream metrics + 7,518-decision cascade ablations
  python scripts/reproduce.py --from-predictions
  python scripts/reproduce_cascade_ablations.py

  # Supervision-scaling, selective-routing, complementarity, and hardware replay (fast mode, ~5s):
  #   - 1,944-item Gold counts & text=null integrity
  #   - 96/96 supervision-scaling CP summary rows (6 model families x 4 sizes x 4 cohorts)
  #   - 672 Protocol-A offline routing rows & 672 Protocol-B online call-rate-drift rows (14-point grid)
  #   - Single-item, batched, and shuffled online routing invariance checks
  #   - 16/16 pairwise Fix/Break/Net/Jaccard complementarity rows
  #   - 60/60 recorded-route Figure 5 replay groups (DEV Fit OOF combiner + DEV Cal CP calibration) & 4 CP Pareto frontiers
  #   - Co-resident GPU batching ratios (BS=8, BS=16, Peak) & 4 OOM status guards
  #   - 80/80 unrounded Holm-Bonferroni step-down adjustments (empirical & plus-one sensitivity)
  python scripts/reproduce_ins_v3.py

  # Optional: Full 80-row x 10,000 paired bootstrap recomputation from raw predictions (~2-3 min CPU)
  python scripts/reproduce_ins_v3.py --full-bootstrap

  # Controlled QLoRA & unified GPU audit (fast mode, ~2s):
  #   - 12/12 strict per-(N, seed) supervision-budget, nested-subset & exact CV-grid checks (union == N, total == N + 178)
  #   - 96/96 QLoRA & 96/96 matched-N Direct DEV Cal threshold replay, stored binary-decision parity (0 flips), and 3-seed summaries
  #   - 48/48 dedicated QLoRA unrounded Holm-Bonferroni adjustments (empirical & plus-one sensitivity)
  #   - Programmatic recomputation of all unified 4-model GPU BS=1 means/quantiles/ratios from raw timings_*.npz,
  #     batching throughput arithmetic, OOM status, and 1,253-item LayerProbe parity bounds
  python scripts/reproduce_qlora_study.py

  # Optional: Full 48-row x 10,000 QLoRA paired bootstrap recomputation from raw predictions (~30s CPU)
  python scripts/reproduce_qlora_study.py --full-bootstrap

  # Fixed 242-budget reallocation (64/178 vs 180/62), >512-token long-post isolation parity,
  # expanded Eval 564/314/291 stability, and non-Qwen N=64 descriptive check (~2s):
  python scripts/reproduce_v35_studies.py

  # Optional: Full 10,000-resample paired bootstrap for 242-budget gap-change verification (~45s CPU)
  python scripts/reproduce_v35_studies.py --full-bootstrap
  ```
- **What Level A does NOT re-execute:** Raw LLM prefill/decoding, neural encoder or QLoRA weight optimization, or live GPU wall-clock timing.

---

## Level B — Feature-Level Refitting & Held-Out Prediction (`NOT RUN` During CPU Release Verification)

- **Required inputs:** Per-split feature caches generated by `scripts/run_inference.py` (Level C Step 2 below) under `<CACHE_DIR>/<split>/`, containing both `bge_m3_embeddings.npz` and `<safe_backbone>_raw_outputs.npz` (for `dev_fit` and `dev_cal` during fitting, plus `eval`, `temporal`, `crisislext26`, and `rumoureval_reddit` for held-out prediction; 7 candidate layers spanning 50%–100% depth across 6 LLMs, cast to `float32` on `Gemma3-12B`).
- **Why omitted from public archive:** High-dimensional per-item neural activations are derived from non-redistributable third-party social texts and exceed lightweight archival size limits.
- **Concrete CLI entry points (run strictly after generating `<CACHE_DIR>/dev_fit/` and `<CACHE_DIR>/dev_cal/` caches):**
  ```bash
  # Fit LayerProbe, State-Fusion, OOD Guard, ConfCascade, and DEV Cal operating points
  # Writes <BUNDLE_DIR>/Qwen2_5_7B_bundle.json and sibling <BUNDLE_DIR>/Qwen2_5_7B_bundle.ood.npz
  python scripts/fit.py \
      --mode fit \
      --cache-dir <CACHE_DIR> \
      --backbone Qwen2.5-7B \
      --model-bundle <BUNDLE_DIR>/Qwen2_5_7B_bundle.json

  # Score a held-out split from cached features into an evaluate.py-compatible .npz
  python scripts/fit.py \
      --mode predict \
      --cache-dir <CACHE_DIR> \
      --backbone Qwen2.5-7B \
      --model-bundle <BUNDLE_DIR>/Qwen2_5_7B_bundle.json \
      --split eval \
      --out-predictions <PRED_DIR>/Qwen2_5_7B_eval_predictions.npz
  ```
- **Status:** Calibration, fusion, routing, probe, and CLI/bundle interfaces are verified by unit tests (`tests/test_calibration.py`, `tests/test_ins_v3_study.py`, `tests/test_qlora_study.py`, `tests/test_cli_and_bundle_interfaces.py`); end-to-end refitting from regenerated hidden states was not re-executed (`NOT RUN`).

---

## Level C — Full End-to-End Hydration, Inference, Fine-Tuning, QLoRA & GPU Timing (`NOT RUN` During CPU Release Verification)

- **Required inputs:**
  1. Reconstructed local directory `<HYDRATED_DIR>` matching the repository layout (`core/{dev_fit,dev_cal,eval,temporal}.jsonl` and `external/{crisislext26,rumoureval_reddit}.jsonl`) with verified non-null text matching each item's canonical `text_sha256` and structural metadata (`published_utc`, `is_reply`, `is_quote`, `has_media`).
  2. Pinned open-weights models listed in `configs/models.json` and `configs/supervised_encoder_config.json`.
- **Hardware:** NVIDIA GPU with >= 16 GiB VRAM (archived measurements used one RTX 5060 Ti 16 GiB, CUDA-synchronized, 72% memory cap without CPU offloading; all memory figures reported in binary `GiB = bytes / 1024^3`).

### Step 1 — Hydrate and Verify Local Texts (`scripts/prepare_data.py`)

All four upstream sources are required to populate the full 1,944-item benchmark (`1,057` core Bluesky posts, `527` core Twitter/X posts, `180` CrisisLexT26 tweets, and `180` RumourEval 2019 Reddit posts):

```bash
# 1a. Hydrate 1,057 core Bluesky posts via public AT Protocol API
python scripts/prepare_data.py --hydrate-bluesky --out-dir <HYDRATED_DIR>

# 1b. Join locally hydrated 527 core Twitter/X posts (JSONL with source_id/tweet_id and text)
python scripts/prepare_data.py --join-twitter-jsonl <HYDRATED_TWITTER_JSONL> --out-dir <HYDRATED_DIR>

# 1c. Join official external corpora (180 CrisisLexT26 + 180 RumourEval 2019 Reddit)
python scripts/prepare_data.py --join-crisislex <CRISISLEX_ROOT> --out-dir <HYDRATED_DIR>
python scripts/prepare_data.py --join-rumoureval <RUMOUREVAL_ROOT> --out-dir <HYDRATED_DIR>

# 1d. Strictly verify all 1,944/1,944 texts, IDs, order, canonical admission_label parity, SHA-256 digests, and metadata
# Exits with non-zero status code (1) if any file/text/label is missing, mismatched, or reordered
python scripts/prepare_data.py --verify-dir <HYDRATED_DIR>
```

### Step 2 — Generate Per-Split Feature Caches (`scripts/run_inference.py`)

Fitting (`scripts/fit.py --mode fit`) requires both `BGE-M3` embeddings and frozen LLM outputs for `dev_fit` and `dev_cal`; held-out scoring (`--mode predict`) additionally requires caches for `eval`, `temporal`, `crisislext26`, and `rumoureval_reddit`. Each call writes to `<CACHE_DIR>/<split>/`:

```bash
# Generate BGE-M3 and Qwen2.5-7B caches for DEV Fit & DEV Cal (minimum required for scripts/fit.py)
for SPLIT in dev_fit dev_cal eval temporal; do
  python scripts/run_inference.py \
      --input-jsonl <HYDRATED_DIR>/core/${SPLIT}.jsonl \
      --cache-dir <CACHE_DIR> \
      --split ${SPLIT} \
      --backbone BGE-M3

  python scripts/run_inference.py \
      --input-jsonl <HYDRATED_DIR>/core/${SPLIT}.jsonl \
      --cache-dir <CACHE_DIR> \
      --split ${SPLIT} \
      --backbone Qwen2.5-7B
done

for SPLIT in crisislext26 rumoureval_reddit; do
  python scripts/run_inference.py \
      --input-jsonl <HYDRATED_DIR>/external/${SPLIT}.jsonl \
      --cache-dir <CACHE_DIR> \
      --split ${SPLIT} \
      --backbone BGE-M3

  python scripts/run_inference.py \
      --input-jsonl <HYDRATED_DIR>/external/${SPLIT}.jsonl \
      --cache-dir <CACHE_DIR> \
      --split ${SPLIT} \
      --backbone Qwen2.5-7B
done
```

### Step 3 — Fit Model Bundle (`scripts/fit.py`)

Run after Step 2 populates `<CACHE_DIR>/dev_fit/` and `<CACHE_DIR>/dev_cal/`:

```bash
python scripts/fit.py \
    --mode fit \
    --cache-dir <CACHE_DIR> \
    --backbone Qwen2.5-7B \
    --model-bundle <BUNDLE_DIR>/Qwen2_5_7B_bundle.json
```

This writes `<BUNDLE_DIR>/Qwen2_5_7B_bundle.json` (containing `backbone`, `bge_head`, `layerprobe.layer`, scaler/linear parameters, `confcascade_probe`, and `operating_points`) plus the required sibling `<BUNDLE_DIR>/Qwen2_5_7B_bundle.ood.npz`.

### Step 4 — Fine-Tune Compact Encoders (`scripts/train_supervised_encoder.py`)

`scripts/train_supervised_encoder.py` exposes both protocols explicitly via `--protocol` so weights from the two protocols are never conflated:

```bash
# 4a. Matched-scaling N=513 protocol (produces the exact checkpoint protocol timed in Step 7):
# saves <ENC_CKPT_DIR>/<Model>_matched_scaling_N513_s<seed>/ (is_reply_True/False, lr=3e-5, epochs=5)
python scripts/train_supervised_encoder.py \
    --model RoBERTa-base-FT \
    --protocol matched_scaling \
    --data-dir <HYDRATED_DIR> \
    --out-dir <ENC_OUT>/roberta_matched \
    --save-checkpoints-dir <ENC_CKPT_DIR>

python scripts/train_supervised_encoder.py \
    --model DeBERTa-v3-base-FT \
    --protocol matched_scaling \
    --data-dir <HYDRATED_DIR> \
    --out-dir <ENC_OUT>/deberta_matched \
    --save-checkpoints-dir <ENC_CKPT_DIR>

# 4b. Full-data N=513 5-fold CV reference configuration (default --protocol full_data_reference):
# saves <ENC_CKPT_DIR>/<Model>_fullref_N513_s<seed>/ (is_reply=1/0, 5-fold CV)
python scripts/train_supervised_encoder.py \
    --model DeBERTa-v3-base-FT \
    --protocol full_data_reference \
    --data-dir <HYDRATED_DIR> \
    --out-dir <ENC_OUT>/deberta_fullref \
    --save-checkpoints-dir <ENC_CKPT_DIR>
```

> **Training-protocol separation:** `--protocol matched_scaling` reproduces the matched-scaling `N=513` checkpoint configuration timed in `results/qlora_study/unified_4model_*.csv` (`RoBERTa_base_FT` `micro_bs=8, grad_accum=2, bf16`; `DeBERTa_v3_base_FT` `micro_bs=4, grad_accum=4, fp32`; `is_reply_True/False` `baseline_text`; `lr=3e-5, epochs=5`), whereas `--protocol full_data_reference` implements the 5-fold CV full-data reference configuration (`is_reply=1/0`). Each saved checkpoint records its exact `training_protocol` inside `checkpoint_metadata.json`; weights from the two protocols are distinct artifacts and must not be interchanged for accuracy reproduction (see `results/ins_supervision_scaling/n513_reconciliation.csv`).

### Step 5 — Strict Per-`(N, seed)` 4-Bit QLoRA Adaptation (`scripts/train_qlora_strict_cv.py`)

```bash
python scripts/train_qlora_strict_cv.py \
    --hydrated-data-dir <HYDRATED_DIR> \
    --manifest results/ins_supervision_scaling/subset_manifest.csv \
    --model-name-or-path Qwen/Qwen2.5-7B-Instruct \
    --output-dir <QLORA_OUT>
```

Each trained run saves its PEFT `CAUSAL_LM` adapter to `<QLORA_OUT>/qlora_N{N}_s{seed}` (e.g., `<QLORA_OUT>/qlora_N513_s20260928`), which passes directly to `scripts/benchmark_unified_4model_gpu.py --qlora-adapter`.

### Step 6 — Formal Single-Stream GPU Latency Benchmark (`scripts/benchmark_latency.py`)

```bash
python scripts/benchmark_latency.py \
    --mode formal \
    --backbone Qwen2.5-7B \
    --model-bundle <BUNDLE_DIR>/Qwen2_5_7B_bundle.json \
    --data-dir <HYDRATED_DIR> \
    --out-json <LAT_OUT>/Qwen2_5_7B_latency.json
```

**Formal runtime prerequisites verified by `benchmark_latency.py --mode formal`:**
1. `<HYDRATED_DIR>` contains verified `core/dev_fit.jsonl` (providing the 10 fixed warmup public IDs in `configs/latency_protocol.json`), `core/eval.jsonl` (564), `core/temporal.jsonl` (329), `external/crisislext26.jsonl` (180), and `external/rumoureval_reddit.jsonl` (180), matching `data/` manifests in ID set, canonical order, `text_sha256`, and structural metadata.
2. `<BUNDLE_DIR>/Qwen2_5_7B_bundle.json` exists alongside its sibling `<BUNDLE_DIR>/Qwen2_5_7B_bundle.ood.npz` (`E_fit_l2`).
3. `results/predictions/` (`--predictions-dir`), `configs/models.json` (`config_sha256` & `yes`/`no` token ID checks), `configs/prompts.json`, and `configs/latency_protocol.json` are present.
4. CUDA GPU available with both `BGE-M3` (`bf16`) and the 4-bit NF4 LLM fully GPU-resident (`check_gpu_residency` raises on any CPU/disk/meta offload).

### Step 7 — Unified Standalone 4-Model Single-GPU Benchmark (`scripts/benchmark_unified_4model_gpu.py`)

```bash
python scripts/benchmark_unified_4model_gpu.py \
    --hydrated-data-dir <HYDRATED_DIR> \
    --roberta-ckpt <ENC_CKPT_DIR>/RoBERTa_base_FT_matched_scaling_N513_s20260928 \
    --deberta-ckpt <ENC_CKPT_DIR>/DeBERTa_v3_base_FT_matched_scaling_N513_s20260928 \
    --qwen-base Qwen/Qwen2.5-7B-Instruct \
    --qlora-adapter <QLORA_OUT>/qlora_N513_s20260928 \
    --probe-bundle <BUNDLE_DIR>/Qwen2_5_7B_bundle.json \
    --output-dir <UNIFIED_GPU_OUT>
```

- `--hydrated-data-dir` is strictly validated by `load_hydrated_splits(..., verify_texts=True)` against public `data/` manifests (non-empty text, canonical `text_sha256`, ID order, and structural metadata) before any training or timing starts; passing dehydrated `data/` fails immediately.
- `--probe-bundle` natively reads `scripts/fit.py`'s nested JSON bundle (`layerprobe.layer`, `scaler_mean`, `scaler_scale`, `coef`, `intercept`, `backbone`, and `operating_points`) as its primary format, while retaining backwards compatibility with legacy `.npz` probe bundles (`layer_idx`, `scaler_mean`, `scaler_scale`, `coef`, `intercept`; falling back to `configs/standalone_cp_thresholds.json` when thresholds are absent).
- `--qlora-adapter` validates `adapter_config.json` (`peft_type="LORA"`, `task_type="CAUSAL_LM"`, compatible base model) matching the directory written by `scripts/train_qlora_strict_cv.py`.
- `--roberta-ckpt` and `--deberta-ckpt` consume the matched-scaling `N=513, seed=20260928` checkpoints produced by Step 4a (`--protocol matched_scaling --save-checkpoints-dir <ENC_CKPT_DIR>`).

### Step 8 — Paired Unbucketed vs. Long-Post Isolation (`>512` Tokens) GPU Benchmark (`scripts/benchmark_long_post_isolation.py`)

```bash
python scripts/benchmark_long_post_isolation.py \
    --hydrated-data-dir <HYDRATED_DIR> \
    --qwen-model-path Qwen/Qwen2.5-7B-Instruct \
    --layerprobe-json <BUNDLE_DIR>/Qwen2_5_7B_layerprobe_head.json \
    --output-dir <ISOLATION_GPU_OUT>
```

Replaces `--layerprobe-json` with `--qlora-adapter-dir <QLORA_OUT>/qlora_N513_s20260928` to run the paired unmerged QLoRA comparison.

---

## Online Routing Protocol Details

- **Online `OOD-aware Score` tier offset:** Frozen solely on `DEV Cal` (`C_cal = max(s_cal) - min(s_cal) + 110.0 = 123.064366`), guaranteeing identical item-by-item online execution under single-item, batched, and shuffled stream orderings.
- **Online `Random` baseline:** Evaluated via independent per-item `Bernoulli(b)` sampling across 5 seeds.
- **Full 14-point budget grid:** `{0%, 5%, 10%, 15%, 20%, 25%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100%}` verified across all 672 Protocol A and 672 Protocol B rows in `scripts/reproduce_ins_v3.py`.
