# OpenWeb-EventAdmission

**Open-Web Event Admission: A Human-Annotated Benchmark and Complete-Stream Evaluation**

[![Benchmark](https://img.shields.io/badge/Benchmark-1%2C944%20Human--Annotated%20Items-345381)](data/README.md)
[![Backbones](https://img.shields.io/badge/Models-6%20Frozen%20LLMs%20%2B%202%20FT%20Encoders%20%2B%20BGE--M3-68A7BE)](configs/models.json)
[![Reproduction](https://img.shields.io/badge/CPU%20Replay-78%20Core%20%2B%2016%20FT%20%2B%20Ablations-789681)](docs/reproduction.md)
[![License](https://img.shields.io/badge/Code%20License-MIT-D6B483)](LICENSE)

> **Research Question:** *Which incoming Web posts provide sufficient standalone evidence of a concrete real-world event to warrant admission into downstream event organization?*

<p align="center">
  <img src="assets/task_definition.png" alt="Item-level event admission versus event mention linking using the 2011 Tohoku Earthquake report and preparedness commentary" width="96%"/>
</p>
<p align="center"><em>Item-level event admission versus event mention linking: both posts reference the same canonical earthquake entry, yet only the concrete event report warrants admission into downstream event organization.</em></p>

---

## Overview

Open-web event organization pipelines—covering indexing, clustering, event linking, and timeline construction—operate over continuous social streams dominated by opinions, advice, and conversational replies. **Item-level event admission** formalizes the upstream entry-gate decision: judging from visible text and minimal item metadata alone whether an incoming post provides standalone evidence of a concrete real-world occurrence.

This repository releases the **OpenWeb-EventAdmission** human-annotated gold labels, native source identifiers, canonical verification hashes, annotation guidelines, complete-stream evaluation code, frozen-LLM probing and cascading implementations (**LayerProbe** and **ConfCascade**), fine-tuned compact encoder baselines (**DeBERTa-v3-base-FT** and **RoBERTa-base-FT**), cascade component ablation scripts, sanitized prediction artifacts for CPU-only reproduction, and automated tests.

---

## Dataset

We release **1,944 human-annotated items** across **three independent resources** spanning Bluesky, Twitter/X, and Reddit under one unified binary guideline ([annotation guidelines](data/annotation_guidelines.md); [data documentation](data/README.md)):

<p align="center">
  <img src="assets/dataset_overview.png" alt="Core 1,584-item benchmark hierarchy, disjoint development and held-out splits, and human annotation protocol" width="96%"/>
</p>
<p align="center"><em>Core 1,584-item benchmark hierarchy and human annotation protocol (the table below summarizes both the core splits and the 360 separately evaluated external re-annotations).</em></p>

| Resource | Split | Items | Double-Ann. | Admitted (`1`) | Admission Rate | Role |
|---|---|---:|---:|---:|---:|---|
| **Core Benchmark** | `DEV Fit` | 513 | 190 | 123 | 23.98% | Model/probe/encoder fitting & OOD anchor |
| **Core Benchmark** | `DEV Cal` | 178 | 178 | 60 | 33.71% | Operating-point calibration (`FPR ≤ 20%`) |
| **Core Benchmark** | `Eval` | 564 | 314 | 185 | 32.80% | Multi-source internal evaluation (Bluesky + Twitter/X) |
| **Core Benchmark** | `Temporal` | 329 | 191 | 16 | 4.86% | Independent Bluesky Window 2 stream |
| **External Resource** | `CrisisLexT26` | 180 | 180 | 105 | 58.33% | Zero-adaptation test (Twitter 2012–2013; 26 crises) |
| **External Resource** | `RumourEval 2019 Reddit` | 180 | 180 | 10 | 5.56% | Zero-adaptation test (2009–2018 sample; 65 threads) |
| **Total** | **Three Independent Resources** | **1,944** | **1,233** | **499** | **25.67%** | **Evaluated separately; zero AI-generated gold** |

- **Human reliability:** Core planned double-annotated items (`n = 776`) reach Cohen's $\kappa = 0.850$ (95% CI `[0.806, 0.890]`, `94.33%` raw agreement); supplemental `DEV Fit` double items (`n = 97`) reach $\kappa = 0.754$; external cohorts (`n = 360`, 100% double-annotated) reach combined $\kappa = 0.877$ (Gwet's AC1 = `0.908`; [`data/agreement.csv`](data/agreement.csv)).
- **Data distribution:** Raw third-party social media post texts are not included directly. The repository provides human gold labels, native identifiers (Bluesky AT-URIs, Twitter/X IDs, CrisisLexT26 and RumourEval 2019 keys), canonical SHA-256 verification hashes, and local reconstruction scripts ([`scripts/prepare_data.py`](scripts/prepare_data.py)).

---

## Key Benchmark Findings

1. **Natural-Stream Sparsity:** Roughly 5% of posts qualify for admission in two independently sampled Bluesky evaluation streams—`4.65%` (`8/172`) in Window 1 `Eval-Random` and `4.86%` (`16/329`) in Window 2 `Temporal` (`5.30%` = `23/434` across all Window 1 random items combined). Sampled Reddit replies admit `2.86%` (`4/140`; stratified conversation subset, not platform-wide prevalence).
2. **Bidirectional Divergence from Related Tasks:** In `CrisisLexT26`, third-party human *informativeness* labels disagree bidirectionally with independent human admission on `48/150` (`32.00%`) crisis-related tweets (`22/90` informative rejected; `26/60` non-informative admitted). In `DEV Fit`, `82/122` (`67.21%`) unanimously annotated posts co-triggered by two `EVENTX` extractors (Iqbal et al., Findings IJCNLP-AACL 2026) are rejected for admission (model proxy evidence, not human mention gold).
3. **Complete-Stream Scoring Gaps:** Candidate-dependent pipelines leave admissible inputs unscored, creating upstream loss that threshold tuning cannot recover (e.g., on `Eval`, `Qwen2.5-7B Extraction` misses `18` positives from missing scores alongside `11` threshold rejections, with `VALID_EMPTY` at `1/43 = 2.33%` vs. `TECH_FAILURE` at `17/43 = 39.53%`; see [`results/failure_states.csv`](results/failure_states.csv)).

---

## Methods

We evaluate three complementary admission paradigms under the identical `DEV Fit` / `DEV Cal` protocol (details in [`docs/methodology.md`](docs/methodology.md), [`configs/models.json`](configs/models.json), and [`configs/supervised_encoder_config.json`](configs/supervised_encoder_config.json)):

<p align="center">
  <img src="assets/method_overview.png" alt="Architecture of LayerProbe and ConfCascade separating online frozen inference from offline DEV Cal calibration" width="96%"/>
</p>

- **LayerProbe (Frozen LLM Probing):** An L2-regularized logistic regression probe trained on normalized and standardized frozen hidden representations from a `DEV Fit` CV-selected intermediate layer across six frozen open-weights LLMs (`Qwen2.5-7B`, `Mistral-7B`, `Phi-4-mini`, `GLM-4-9B`, `Qwen3-14B`, `Gemma3-12B`), scoring every post in a single forward prefill without candidate generation.
- **ConfCascade (FPR-Calibrated Cascading):** Pairs an empirical Tier-0 early-rejection gate (`BGE-M3 + LR` + 5-NN cosine OOD guard) with Tier-1 out-of-fold score fusion (`LayerProbe` or `State-Fusion`) and conservative Clopper-Pearson (`CP`) operating-point calibration on `DEV Cal` (`N_neg = 118`, `k_max = 18`, empirical cap = `15.25%`, one-sided upper bound = `19.44%` at $\alpha = 0.20, \delta = 0.15$).
- **Compact Fine-Tuned Supervised Encoders:** Full-parameter fine-tuned `DeBERTa-v3-base-FT` (`float32`, 184M) and `RoBERTa-base-FT` (`bfloat16`, 125M), selected strictly via 5-fold `StratifiedGroupKFold` CV on `DEV Fit` and evaluated across 3 pre-specified seeds (`20260928–20260930`). Optional `BGE-M3-FT` (568M) is transparently marked `NOT RUN` after exceeding our 16 GB WDDM VRAM cap.

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Inspect benchmark splits and positive rates
python scripts/prepare_data.py --stats

# 2. CPU-only reproduction from frozen predictions (78 core/external rows = 510 metrics)
python scripts/reproduce.py --from-predictions

# 3. Verify fine-tuned compact encoder results (16 summary + 48 per-seed rows)
python scripts/evaluate_supervised_encoder.py

# 4. Verify ConfCascade component ablation & OOD guard breakdown (7,518 item-backbone decisions)
python scripts/reproduce_cascade_ablations.py

# 5. Optional: recompute the 24 headline 10,000x stratified/cluster paired bootstrap CIs
python scripts/reproduce.py --from-predictions --bootstrap

# 6. Run full automated test suite
pytest -v tests/
```

See [`docs/reproduction.md`](docs/reproduction.md) for single-backbone diagnostics, local text reconstruction, CPU re-fitting (Level B), and GPU inference/training/timing (Level C).

---

## Main Results

Six-backbone macro-averaged complete-stream performance and 3-seed fine-tuned encoder comparisons across two internal cohorts (`Eval`, `Temporal`) and two zero-adaptation external cohorts (`CrisisLexT26`, `RumourEval 2019 Reddit`; full tables in [`results/`](results/)):

| Method | Eval AUROC | Eval F1 / FPR | Temporal AUROC | Temporal F1 / FPR | CrisisLexT26 AUROC | CrisisLexT26 F1 / FPR | Reddit AUROC | Reddit F1 / FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Direct` (calibrated, 6-LLM) | 0.8849 | 72.7% / 21.2% | 0.9352 | 49.4% / 7.2% | 0.7850 | 74.3% / 45.6% | 0.7779 | 27.4% / 15.1% |
| `Extraction` (6-LLM) | 0.8530 | 72.1% / 23.2% | 0.8230 | 33.9% / 11.0% | 0.7956 | 77.4% / 40.9% | 0.7617 | 27.0% / 16.2% |
| `BGE-M3 + LR` (frozen) | 0.9095 | 74.9% / 23.5% | 0.9012 | 49.0% / 6.7% | 0.7479 | 76.7% / 46.7% | 0.8576 | 41.2% / 10.0% |
| `RoBERTa-base-FT (CP, 3-seed)` | 0.9388 | 80.6% / 13.8% | 0.9432 | 59.0% / 2.9% | 0.8326 | 81.3% / 36.4% | 0.9088 | 48.8% / 8.4% |
| `DeBERTa-v3-base-FT (CP, 3-seed)` | 0.9482 | 82.3% / 14.2% | 0.9060 | 64.2% / 1.9% | **0.8445** | **82.1%** / 31.6% | **0.9312** | 50.2% / 7.1% |
| `State-Fusion (Nom, 6-LLM)` | 0.9090 | 75.9% / 21.5% | 0.9445 | 50.7% / 7.4% | 0.8260 | 79.5% / 49.8% | 0.8423 | 37.0% / 13.3% |
| `LayerProbe (Nom, 6-LLM)` | 0.9497 | 80.7% / 18.9% | **0.9715** | 56.4% / 6.1% | 0.8283 | 77.7% / 38.2% | 0.9292 | 43.6% / 12.2% |
| `ConfCascade-Probe (CP, 6-LLM)` | **0.9539** | **82.4%** / 15.4% | 0.9640 | **66.2%** / 3.3% | 0.8310 | 78.0% / 33.6% | 0.9299 | **52.3%** / 6.5% |

<p align="center">
  <img src="assets/key_results.png" alt="Cross-dataset generalization across Eval, Temporal, CrisisLexT26, and RumourEval Reddit: macro AUROC, actual FPR vs. 20% DEV target, and online Tier-0 early rejection vs. live single-stream GPU latency change" width="96%"/>
</p>

**Observed Operating Boundaries:**
- **Fine-tuned compact encoders vs. frozen LLM probing:** When task-specific fine-tuning is permissible, `DeBERTa-v3-base-FT` (`17.6 ms/item`, `0.85 GB` VRAM) and `RoBERTa-base-FT` (`6.3 ms/item`, `0.32 GB` VRAM) offer strong standalone gates—matching frozen LLM probing on `Eval` and `Reddit` and beating standalone `LayerProbe (CP)` F1 on `CrisisLexT26`—while frozen `LayerProbe` retains stronger sparse cross-window `Temporal` AUROC (`0.9715` vs. `0.9060±0.0384`) without fine-tuning seed variance.
- **Ranking vs. threshold transfer across all model families:** Every model family overshoots the 20% FPR cap on `CrisisLexT26` (`ConfCascade-Probe CP`: `33.56%`, `0/6` backbones; `DeBERTa-v3-base-FT CP`: `31.56%`, `0/3` seeds; `RoBERTa-base-FT CP`: `36.44%`, `0/3` seeds), driven by hard `Related and informative` non-event tweets (`52.27%` FPR vs. `25.79%` on remaining negatives).
- **Cascade decomposition & regime-dependent efficiency:** Component ablation ([`results/cascade_ablation.csv`](results/cascade_ablation.csv)) shows that dual-signal score fusion accounts for `ConfCascade-Probe (CP)`'s operating-point F1 gains over standalone `LayerProbe (CP)`, whereas Tier-0 early rejection preserves all `7,518/7,518` calibrated binary decisions and cuts live single-stream GPU latency by `39.11%` (`Temporal`), `20.96%` (`Reddit`), and `12.38%` (`Eval`), while adding `+5.13%` overhead on dense `CrisisLexT26` (`98.9%` escalation). Removing the 5-NN OOD guard alters only `7/1,253` routes (all negative, `0` positives rescued, `0` decision changes).
- **Downstream trade-off:** In controlled `CrisisLexT26` retrieval filtering, `ConfCascade-Probe (CP)` removes `39.75%` of candidates while retaining `82.10%` of third-party relevant documents (outperforming equal-size random pruning without confirmed nDCG@5 gain over unfiltered retrieval).

---

## Citation

If you use this benchmark, evaluation framework, or code, please cite the accompanying paper (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{openweb_event_admission_2026,
  title  = {Open-Web Event Admission: A Human-Annotated Benchmark and Complete-Stream Evaluation},
  author = {Anonymous Authors},
  year   = {2026}
}
```

When using the external splits or `EVENTX` baselines, please also cite CrisisLexT26 (Olteanu et al., CSCW 2015), RumourEval 2019 (Gorrell et al., SemEval 2019), and EVENTX (Iqbal et al., Findings of IJCNLP-AACL 2026).

---

## License

- **Code, evaluation scripts, and configuration files:** [MIT License](LICENSE).
- **Derived human gold annotations, splits, and guidelines:** Shared for academic research use (see [`data/README.md`](data/README.md)).
- **Third-party source content:** Original Bluesky, Twitter/X, CrisisLexT26, and RumourEval 2019 posts remain governed by their respective platform terms and upstream dataset licenses and are not redistributed here.
