# Reproduction Guide

This repository supports three distinct verification and reproduction levels:

- **Level A — Frozen Prediction Replay (CPU-only, no raw social text or GPU required):** Recomputes all **78 result rows (510 metrics)** across `Eval`, `Temporal`, `CrisisLexT26`, and `RumourEval 2019 Reddit`, plus optional 10,000× formal stratified/cluster paired bootstrap CIs for the 24 headline comparisons (6 per test set), directly from `results/predictions/*.npz`.
- **Level B — Re-fitting from Archived Feature Caches (CPU):** Re-fits `BGE-M3 + LR`, surface/fusion heads, 7-layer CV `LayerProbe`, OOF `ConfCascade-Probe` / `ConfCascade-Fusion`, and `DEV Cal` Nominal/CP thresholds via `scripts/fit.py --mode fit` and scores held-out splits via `scripts/fit.py --mode predict`.
- **Level C — Fresh End-to-End GPU Inference:** Reconstructs local benchmark texts via `scripts/prepare_data.py`, extracts frozen LLM outputs and `BGE-M3` embeddings via `scripts/run_inference.py`, and executes Level B fitting and evaluation.

---

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Level A and Level B require only CPU packages (`numpy`, `scipy`, `scikit-learn`, `pytest`). Level C additionally requires CUDA-enabled `torch`, `transformers`, `accelerate`, and `bitsandbytes` (16 GB VRAM recommended; measured peak VRAM across all six NF4 backbones is `13.47 GB`).

---

## Level A: Instant CPU Reproduction & Statistical Verification

```bash
# 1. Inspect splits and label counts
python scripts/prepare_data.py --stats

# 2. Recompute all 78 rows (510 metrics) across all 4 test sets
python scripts/reproduce.py --from-predictions

# 3. Recompute formal 10,000x stratified/cluster paired bootstrap CIs
python scripts/reproduce.py --from-predictions --bootstrap

# 4. Run single-backbone complete-stream diagnostics (e.g., Qwen2.5-7B Extraction on Eval)
python scripts/evaluate.py \
  --predictions results/predictions/core_eval_temporal_predictions.npz \
  --split eval --backbone Qwen2.5-7B --method Extraction

# 5. Run NaN-safe stratified paired bootstrap for a single backbone
python scripts/evaluate.py \
  --predictions results/predictions/core_eval_temporal_predictions.npz \
  --split eval --backbone Qwen2.5-7B --method LayerProbe --compare-to Direct --n-boot 1000

# 6. Run automated test suite
pytest -v tests/
```

---

## Level B & C: Local Text Reconstruction, GPU Inference, and Re-Fitting

### Step 1: Reconstruct Local Texts into `local_data/`

```bash
python scripts/prepare_data.py --hydrate-bluesky --out-dir local_data/
python scripts/prepare_data.py --join-twitter-jsonl /path/to/hydrated_tweets.jsonl --out-dir local_data/
python scripts/prepare_data.py --join-crisislex /path/to/CrisisLexT26 --out-dir local_data/
python scripts/prepare_data.py --join-rumoureval /path/to/rumoureval2019 --out-dir local_data/
python scripts/prepare_data.py --verify-dir local_data/
```

### Step 2: Run Frozen Inference (Unified Per-Split Subdirectory Cache Layout)

All caches are written under `<cache_dir>/<split>/` (`bge_m3_embeddings.npz` and `<safe_backbone>_raw_outputs.npz`). By default, `scripts/run_inference.py` verifies each split strictly against the repository's public dehydrated `data/` manifests (IDs, order, canonical SHA-256, and structural metadata) and checks each LLM's `config.json` SHA-256 against `configs/models.json`.

**Historical BGE-M3 encoding protocols:**
- **Core 1,584 splits (`dev_fit`, `dev_cal`, `eval`, `temporal`):** Reused archived DEV/Eval caches and computed the remaining 384 items on **CPU (`float32`, `batch_size=8`, `max_length=8192`)** using pinned revision `5617a9f61b028005a4858fdac845db406aefb181` (`--bge-protocol core_cpu_fp32_bs8`, selected automatically for core splits).
- **External 360 splits (`crisislext26`, `rumoureval_reddit`) & live GPU latency:** Computed on **CUDA GPU (`bfloat16`, `batch_size=1`, `max_length=8192`)** (`--bge-protocol external_gpu_bf16_bs1`, selected automatically for external splits).
- **Bitwise reproduction boundary:** Archived prediction replay (Level A) reproduces all 78 rows / 510 metrics and 24 headline bootstrap CIs deterministically on CPU. Archived feature re-fitting (Level B) reproduces model parameters and thresholds given cached features. Fresh inference (Level C) may show tiny floating-point rounding differences relative to archived caches across CUDA/PyTorch/driver versions and has **not** been re-executed from scratch on the public scripts.

```bash
for SPLIT in dev_fit dev_cal eval temporal; do
  python scripts/run_inference.py --input-jsonl local_data/core/${SPLIT}.jsonl --cache-dir local_cache/ --split ${SPLIT} --backbone BGE-M3 --bge-protocol core_cpu_fp32_bs8
  python scripts/run_inference.py --input-jsonl local_data/core/${SPLIT}.jsonl --cache-dir local_cache/ --split ${SPLIT} --backbone Qwen2.5-7B --layer-mode all
done
```

Use `--layer-mode all` to extract all 7 candidate layers for full CV layer selection, or `--layer-mode selected` to extract only the frozen selected layer from `configs/models.json`. `Gemma3-12B` automatically loads via `AutoModelForImageTextToText` with `gemma3_user_merge`, `dtype=torch.bfloat16`, and exports hidden states in native `float32`. For exploratory runs on non-canonical splits, pass `--research-mode` explicitly.

### Step 3: Fit on DEV Fit/Cal and Score Held-Out Splits

```bash
# Fit complete reloadable bundle strictly on DEV Fit (513) and DEV Cal (178)
python scripts/fit.py \
  --mode fit \
  --cache-dir local_cache/ \
  --backbone Qwen2.5-7B \
  --model-bundle local_cache/bundle_Qwen2_5_7B.json

# Score held-out split and evaluate directly with scripts/evaluate.py
python scripts/fit.py \
  --mode predict \
  --cache-dir local_cache/ \
  --backbone Qwen2.5-7B \
  --model-bundle local_cache/bundle_Qwen2_5_7B.json \
  --split eval \
  --out-predictions local_cache/pred_eval_Qwen2_5_7B.npz

python scripts/evaluate.py \
  --predictions local_cache/pred_eval_Qwen2_5_7B.npz \
  --split eval --backbone Qwen2.5-7B --method ConfCascade_Probe --calibration CP
```

---

## Supplementary Result Tables & Coverage Notes

- **Bootstrap coverage distinction:** `results/paired_comparisons.csv` archives all `384` historical paired metric rows across the four test cohorts (`Eval`: 80, `Temporal`: 80, `CrisisLexT26`: 112, `RumourEval 2019 Reddit`: 112). Running `python scripts/reproduce.py --from-predictions --bootstrap` directly recomputes and verifies the **24 primary headline comparisons** (`6` per dataset, `B = 10,000`, `seed = 20260928`).
- **Additional traceable CSV artifacts in `results/`:**
  - `results/layer_depth_profile.csv`: All 42 candidate-layer probe evaluations across the 6 backbones on both `Eval` and `Temporal`.
  - `results/tier0_early_rejection.csv`: Per-dataset Tier-0 early-rejection rates, positive-loss counts (`Eval` frozen `111/564` vs. live GPU `112/564`), and measured single-stream GPU latency changes.
  - `results/double_agreed_bootstrap.csv`: `Double_Agreed_Only` paired bootstrap sensitivity on `Eval` (`n = 291`) and `Temporal` (`n = 186`).
  - `results/robustness.csv`: IPW, missing-score representation, adjudicated-item exclusion, `Double_Agreed_Only`, and `LayerProbe + Direct` ablation tables.
  - `results/downstream_loss_decomposition.csv`: CrisisLexT26 relevant-document loss decomposition across all 10 policies (26-crisis macro pp + 95% cluster-bootstrap CIs) and 6-category `Information Type` dropped document counts for `ConfCascade-Probe (CP)` (explicitly distinguishing 26-crisis macro vs. document-count denominators).
- **Live Single-Stream GPU Latency Benchmarking (`scripts/benchmark_latency.py` & `configs/latency_protocol.json`):**
  ```bash
  # Formal 1,253-item paper protocol: verifies IDs, split order, canonical SHA-256, and
  # structural metadata against public data/, runs the exact 10 DEV Fit warmup items
  # (5 expected early-reject + 5 expected escalate; excluded from timing) before each path
  # in Round 1 (LP->CC) and Round 2 (CC->LP), and compares live outputs against frozen predictions
  python scripts/benchmark_latency.py \
    --mode formal \
    --backbone Qwen2.5-7B \
    --model-bundle local_cache/bundle_Qwen2_5_7B.json \
    --data-dir local_data/

  # Lightweight debug mode on a single split (tagged formal_paper_reproduction=False)
  python scripts/benchmark_latency.py \
    --mode debug \
    --backbone Qwen2.5-7B \
    --model-bundle local_cache/bundle_Qwen2_5_7B.json \
    --input-jsonl local_data/core/eval.jsonl \
    --max-items 20
  ```
