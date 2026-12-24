# Reproduction Guide

This repository supports three distinct verification and reproduction levels:

- **Level A — Frozen Prediction Replay (CPU-only, no raw social text or GPU required):**
  - Recomputes all **78 core/external result rows (510 metrics)** across `Eval`, `Temporal`, `CrisisLexT26`, and `RumourEval 2019 Reddit`, plus optional 10,000× formal stratified/cluster paired bootstrap CIs for the 24 headline comparisons (`scripts/reproduce.py`).
  - Recomputes all **16 summary rows and 48 per-seed rows** for fine-tuned compact supervised encoders (`DeBERTa-v3-base-FT`, `RoBERTa-base-FT`) directly from `results/predictions/supervised_encoder_predictions.npz` (`scripts/evaluate_supervised_encoder.py`).
  - Recomputes the **4-way ConfCascade component ablation** (`LayerProbe CP`, `Full Ensemble CP`, `ConfCascade-Probe w/o OOD CP`, `ConfCascade-Probe CP`) and 5-NN OOD routing breakdown across all `7,518` item-backbone decisions (`scripts/reproduce_cascade_ablations.py`).
- **Level B — Re-fitting from Archived Feature Caches (CPU):** Re-fits `BGE-M3 + LR`, surface/fusion heads, 7-layer CV `LayerProbe`, OOF `ConfCascade-Probe` / `ConfCascade-Fusion`, and `DEV Cal` Nominal/CP thresholds via `scripts/fit.py --mode fit` and scores held-out splits via `scripts/fit.py --mode predict`.
- **Level C — Fresh End-to-End GPU Inference & Encoder Fine-Tuning:** Reconstructs local benchmark texts via `scripts/prepare_data.py`, extracts frozen LLM outputs and `BGE-M3` embeddings via `scripts/run_inference.py`, fine-tunes compact supervised encoders via `scripts/train_supervised_encoder.py`, and executes Level B fitting and evaluation.

---

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Level A and Level B require only CPU packages (`numpy`, `scipy`, `scikit-learn`, `pytest`). Level C additionally requires CUDA-enabled `torch`, `transformers`, `accelerate`, `sentencepiece` (for `DeBERTa-v3`), and `bitsandbytes` (16 GB VRAM recommended; measured peak VRAM across all six NF4 LLM backbones is `13.47 GB`, `0.85 GB` for `DeBERTa-v3-base-FT`, and `0.32 GB` for `RoBERTa-base-FT`).

---

## Level A: Instant CPU Reproduction & Statistical Verification

```bash
# 1. Inspect splits and label counts
python scripts/prepare_data.py --stats

# 2. Recompute all 78 core/external rows (510 metrics) across all 4 test sets
python scripts/reproduce.py --from-predictions

# 3. Verify fine-tuned supervised encoder metrics (16 summary + 48 per-seed rows)
python scripts/evaluate_supervised_encoder.py

# 4. Verify ConfCascade component ablation & OOD guard routing (7,518 item-backbone decisions)
python scripts/reproduce_cascade_ablations.py

# 5. Recompute formal 10,000x stratified/cluster paired bootstrap CIs (24 headline comparisons)
python scripts/reproduce.py --from-predictions --bootstrap

# 6. Run single-backbone complete-stream diagnostics (e.g., Qwen2.5-7B Extraction on Eval)
python scripts/evaluate.py \
  --predictions results/predictions/core_eval_temporal_predictions.npz \
  --split eval --backbone Qwen2.5-7B --method Extraction

# 7. Run automated test suite
pytest -v tests/
```

---

## Level B & C: Local Text Reconstruction, GPU Inference, Fine-Tuning, and Re-Fitting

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

**Historical provenance & encoding protocols:**
- **`BGE-M3 + LR` and `TF-IDF + LR` hyperparameter provenance:** In the original standalone baseline fitting pipeline on `DEV Fit (n=513)`, both models underwent 5-fold `StratifiedGroupKFold` CV (`seed=20260928`, grouped by `document_group_id`) over `C in {0.01, 0.1, 1.0, 10.0}` × `class_weight in {None, "balanced"}` optimizing AUROC, selecting `BGE-M3 + LR: C=0.01, class_weight=None` and `TF-IDF + LR: C=1.0, class_weight="balanced"`. `scripts/fit.py` directly applies the frozen `BGE-M3 + LR` (`C=0.01, class_weight=None`) configuration downstream without re-tuning.
- **Core 1,584 splits (`dev_fit`, `dev_cal`, `eval`, `temporal`):** Reused archived DEV/Eval caches and computed the remaining 384 items on **CPU (`float32`, `batch_size=8`, `max_length=8192`)** using pinned revision `5617a9f61b028005a4858fdac845db406aefb181` (`--bge-protocol core_cpu_fp32_bs8`).
- **External 360 splits (`crisislext26`, `rumoureval_reddit`) & live GPU latency:** Computed on **CUDA GPU (`bfloat16`, `batch_size=1`, `max_length=8192`)** (`--bge-protocol external_gpu_bf16_bs1`).
- **Bitwise reproduction boundary:** Archived prediction replay (Level A) reproduces all 78 core/external rows, 16 supervised-encoder rows, 16 cascade-ablation rows, and 24 headline bootstrap CIs deterministically on CPU. Fresh GPU inference via public `scripts/run_inference.py` / `scripts/benchmark_latency.py` has **not** been re-executed from scratch on the public scripts (`NOT RUN`).

```bash
for SPLIT in dev_fit dev_cal eval temporal; do
  python scripts/run_inference.py --input-jsonl local_data/core/${SPLIT}.jsonl --cache-dir local_cache/ --split ${SPLIT} --backbone BGE-M3 --bge-protocol core_cpu_fp32_bs8
  python scripts/run_inference.py --input-jsonl local_data/core/${SPLIT}.jsonl --cache-dir local_cache/ --split ${SPLIT} --backbone Qwen2.5-7B --layer-mode all
done
```

### Step 3: Fit on DEV Fit/Cal and Score Held-Out Splits

```bash
python scripts/fit.py \
  --mode fit \
  --cache-dir local_cache/ \
  --backbone Qwen2.5-7B \
  --model-bundle local_cache/bundle_Qwen2_5_7B.json

python scripts/fit.py \
  --mode predict \
  --cache-dir local_cache/ \
  --backbone Qwen2.5-7B \
  --model-bundle local_cache/bundle_Qwen2_5_7B.json \
  --split eval \
  --out-predictions local_cache/pred_eval_Qwen2_5_7B.npz
```

### Step 4: Fine-Tune Compact Supervised Encoders (Level C)

```bash
python scripts/train_supervised_encoder.py \
  --model DeBERTa-v3-base-FT \
  --data-dir local_data/ \
  --out-dir local_cache/deberta_ft/

python scripts/train_supervised_encoder.py \
  --model RoBERTa-base-FT \
  --data-dir local_data/ \
  --out-dir local_cache/roberta_ft/
```

Note: `DeBERTa-v3-base-FT` runs in native `float32` (disentangled attention overflows under `bfloat16` autocast in `transformers 5.15.1`), whereas `RoBERTa-base-FT` trains and evaluates in `bfloat16`. Full-parameter fine-tuning of 568M-parameter `BGE-M3-FT` was designated optional and is marked `NOT RUN` in `configs/supervised_encoder_config.json`.

---

## Supplementary Result Tables & Coverage Notes

- **Bootstrap coverage distinction:** `results/paired_comparisons.csv` archives all `384` historical paired metric rows across the four test cohorts. Running `python scripts/reproduce.py --from-predictions --bootstrap` directly recomputes the **24 primary headline comparisons** (`6` per dataset, `B = 10,000`, `seed = 20260928`). Supplementary fine-tuned encoder comparisons (`32` pairs) are archived in `results/supervised_encoder_bootstrap.csv`.
- **Additional traceable CSV artifacts in `results/`:**
  - `results/supervised_encoder_results.csv`, `results/supervised_encoder_per_seed.csv`, `results/supervised_encoder_latency.csv`, `results/supervised_encoder_bootstrap.csv`: Compact fine-tuned encoder evaluations, live single-stream GPU timing, and supplementary paired bootstrap CIs.
  - `results/cascade_ablation.csv` & `results/ood_guard_analysis.csv`: 4-way `ConfCascade-Probe (CP)` component ablation and 5-NN cosine OOD guard routing breakdown (`ablation GPU latencies: NOT RUN`).
  - `results/long_input_sensitivity.csv`: Common-subset `Eval` sensitivity excluding the sole `>4,096`-token item (`EA-CORE-1100`).
  - `results/layer_depth_profile.csv`, `results/tier0_early_rejection.csv`, `results/double_agreed_bootstrap.csv`, `results/robustness.csv`, `results/downstream_loss_decomposition.csv`.
- **Live Single-Stream GPU Latency Benchmarking (`scripts/benchmark_latency.py` & `configs/latency_protocol.json`):**
  ```bash
  python scripts/benchmark_latency.py \
    --mode formal \
    --backbone Qwen2.5-7B \
    --model-bundle local_cache/bundle_Qwen2_5_7B.json \
    --data-dir local_data/
  ```
