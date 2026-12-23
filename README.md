# OpenWeb-EventAdmission

**When Inputs Receive No Score: Evaluating and Improving Open-Web Event Admission on the Complete Stream**

[![Benchmark](https://img.shields.io/badge/Benchmark-1%2C944%20Human--Annotated%20Items-345381)](data/README.md)
[![Backbones](https://img.shields.io/badge/Backbones-6%20Frozen%20LLMs%20%2B%20BGE--M3-68A7BE)](configs/models.json)
[![Reproduction](https://img.shields.io/badge/CPU%20Replay-78%20Rows%20%2F%20510%20Metrics-789681)](docs/reproduction.md)
[![License](https://img.shields.io/badge/Code%20License-MIT-D6B483)](LICENSE)

> **Research Question:** *Which incoming Web posts warrant admission into downstream event organization?*

<p align="center">
  <img src="assets/task_definition.png" alt="Item-level event admission versus event mention linking using the 2011 Tohoku Earthquake report and preparedness commentary" width="96%"/>
</p>
<p align="center"><em>Item-level event admission versus event mention linking: both posts reference the same canonical earthquake entry, yet only the concrete event report warrants admission into downstream event organization.</em></p>

---

## Overview

Open-web event organization pipelines—covering indexing, clustering, event linking, and timeline construction—operate over continuous social streams dominated by opinions, advice, and conversational replies. **Item-level event admission** formalizes the upstream entry-gate decision: judging from visible text and minimal item metadata alone whether an incoming post provides standalone evidence of a concrete real-world occurrence.

This repository releases the **OpenWeb-EventAdmission** human-annotated gold labels, native source identifiers, canonical verification hashes, annotation guidelines, complete-stream evaluation code, frozen-backbone implementations (**LayerProbe** and **ConfCascade**), sanitized prediction artifacts for CPU-only reproduction, and automated tests.

---

## Dataset

We release **1,944 human-annotated items** across **three independent resources** spanning Bluesky, Twitter/X, and Reddit under one unified binary guideline ([annotation guidelines](data/annotation_guidelines.md); [data documentation](data/README.md)):

<p align="center">
  <img src="assets/dataset_overview.png" alt="Core 1,584-item benchmark hierarchy, disjoint development and held-out splits, and human annotation protocol" width="96%"/>
</p>
<p align="center"><em>Core 1,584-item benchmark hierarchy and human annotation protocol (the table below summarizes both the core splits and the 360 separately evaluated external re-annotations).</em></p>

| Resource | Split | Items | Double-Ann. | Admitted (`1`) | Admission Rate | Role |
|---|---|---:|---:|---:|---:|---|
| **Core Benchmark** | `DEV Fit` | 513 | 190 | 123 | 23.98% | Model/probe fitting & OOD anchor |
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

1. **Natural-Stream Sparsity:** Approximately 5% of posts qualify for admission in two independently sampled Bluesky evaluation streams—`4.65%` (`8/172`) in Window 1 `Eval-Random` and `4.86%` (`16/329`) in Window 2 `Temporal` (`5.30%` = `23/434` across all Window 1 random items combined). Sampled Reddit replies admit `2.86%` (`4/140`; stratified conversation subset, not platform-wide prevalence).
2. **Bidirectional Divergence from Related Tasks:** In `CrisisLexT26`, third-party human *informativeness* labels disagree bidirectionally with independent human admission on `48/150` (`32.00%`) crisis-related tweets (`22/90` informative rejected; `26/60` non-informative admitted). In `DEV Fit`, `82/122` (`67.21%`) unanimously annotated posts co-triggered by two `EVENTX` extractors (Iqbal et al., Findings IJCNLP-AACL 2026) are rejected for admission (model proxy evidence, not human mention gold).
3. **Complete-Stream Scoring Gaps:** Candidate-dependent pipelines leave admissible inputs unscored, creating upstream loss that threshold tuning cannot recover (e.g., on `Eval`, `Qwen2.5-7B Extraction` misses `18` positives from missing scores alongside `11` threshold rejections, with `VALID_EMPTY` at `1/43 = 2.33%` vs. `TECH_FAILURE` at `17/43 = 39.53%`; see [`results/failure_states.csv`](results/failure_states.csv)).

---

## Methods

All six LLM backbones (`Qwen2.5-7B`, `Mistral-7B`, `Phi-4-mini`, `GLM-4-9B`, `Qwen3-14B`, `Gemma3-12B`) and `BGE-M3` use **frozen backbone parameters** (full mathematical details in [`docs/methodology.md`](docs/methodology.md) and [`configs/models.json`](configs/models.json)).

<p align="center">
  <img src="assets/method_overview.png" alt="Architecture of LayerProbe and ConfCascade separating online frozen inference from offline DEV Cal calibration" width="96%"/>
</p>

- **LayerProbe:** An L2-regularized logistic regression probe trained on normalized and standardized frozen hidden representations from a `DEV Fit` CV-selected intermediate layer, scoring every post in a single forward prefill without candidate generation.
- **ConfCascade (FPR-Calibrated Cascading):** Pairs an empirical Tier-0 early-rejection gate (`BGE-M3 + LR` + 5-NN cosine OOD guard) with Tier-1 out-of-fold score fusion (`LayerProbe` or `State-Fusion`) and conservative Clopper-Pearson (`CP`) operating-point calibration on `DEV Cal` (`N_neg = 118`, `k_max = 18`, empirical cap = `18/118 = 15.25%`, one-sided upper bound = `19.44%` at $\alpha = 0.20, \delta = 0.15$).

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Inspect benchmark splits and positive rates
python scripts/prepare_data.py --stats

# 2. CPU-only reproduction from frozen predictions (78 rows / 510 metrics across 4 test sets)
python scripts/reproduce.py --from-predictions

# 3. Optional: recompute the 24 headline 10,000x stratified/cluster paired bootstrap CIs
python scripts/reproduce.py --from-predictions --bootstrap

# 4. Run automated integrity, metrics, calibration, replay, bootstrap, and latency-interface tests
pytest -v tests/
```

See [`docs/reproduction.md`](docs/reproduction.md) for single-backbone diagnostics, local text reconstruction, CPU re-fitting (Level B), and GPU inference/timing (Level C).

---

## Main Results

Six-backbone macro-averaged complete-stream performance across two internal cohorts (`Eval`, `Temporal`) and two zero-adaptation external cohorts (`CrisisLexT26`, `RumourEval 2019 Reddit`; complete tables in [`results/`](results/)):

| Method | Eval AUROC | Eval F1 / FPR | Temporal AUROC | Temporal F1 / FPR | CrisisLexT26 AUROC | CrisisLexT26 F1 / FPR | Reddit AUROC | Reddit F1 / FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Direct` (calibrated) | 0.8849 | 72.7% / 21.2% | 0.9352 | 49.4% / 7.2% | 0.7850 | 74.3% / 45.6% | 0.7779 | 27.4% / 15.1% |
| `Extraction` | 0.8530 | 72.1% / 23.2% | 0.8230 | 33.9% / 11.0% | 0.7956 | 77.4% / 40.9% | 0.7617 | 27.0% / 16.2% |
| `BGE-M3 + LR` | 0.9095 | 74.9% / 23.5% | 0.9012 | 49.0% / 6.7% | 0.7479 | 76.7% / 46.7% | 0.8576 | 41.2% / 10.0% |
| `State-Fusion (Nom)` | 0.9090 | 75.9% / 21.5% | 0.9445 | 50.7% / 7.4% | 0.8260 | 79.5% / 49.8% | 0.8423 | 37.0% / 13.3% |
| `LayerProbe (Nom)` | 0.9497 | 80.7% / 18.9% | **0.9715** | 56.4% / 6.1% | 0.8283 | 77.7% / 38.2% | 0.9292 | 43.6% / 12.2% |
| `ConfCascade-Probe (CP)` | **0.9539** | **82.4%** / 15.4% | 0.9640 | **66.2%** / 3.3% | **0.8310** | 78.0% / 33.6% | **0.9299** | **52.3%** / 6.5% |

<p align="center">
  <img src="assets/key_results.png" alt="Cross-dataset generalization across Eval, Temporal, CrisisLexT26, and RumourEval Reddit: macro AUROC, actual FPR vs. 20% DEV target, and online Tier-0 early rejection vs. live single-stream GPU latency change" width="96%"/>
</p>

**Observed Operating Boundaries:**
- **Ranking vs. threshold transfer:** `LayerProbe` improves AUROC over calibrated `Direct` prompting across all four cohorts (`+3.63` to `+15.13` pp), but frozen thresholds overshoot `20%` FPR on `CrisisLexT26` (`33.56%` FPR; `52.27%` on `Related and informative` negatives vs. `25.79%` on remaining negatives, with informative negatives accounting for `45.70%` of false admissions). Limited positive counts on `Temporal` (`16`) and `Reddit` (`10`) widen operational intervals.
- **Regime-dependent cascade efficiency & Tier-0 loss:** In live single-stream GPU runs (`RTX 5060 Ti`, NF4, batch size 1), `ConfCascade-Probe (CP)` cuts latency relative to standalone `LayerProbe` by `39.11%` (`Temporal`), `20.96%` (`Reddit`), and `12.38%` (`Eval`), while adding `+5.13%` overhead on `CrisisLexT26` (`98.9%` escalation). Observed frozen Tier-0 positive losses are `0/185` (`Eval`), `0/16` (`Temporal`), `1/105` (`CrisisLexT26`), and `0/10` (`Reddit`; empirical observations, not a zero-risk guarantee).
- **Downstream trade-off:** In controlled `CrisisLexT26` retrieval filtering, `ConfCascade-Probe (CP)` reduces candidates by `39.75%` while retaining `82.10%` of third-party relevant documents (outperforming matched random pruning without confirmed nDCG@5 gain over unfiltered retrieval).

---

## Citation

If you use this benchmark, evaluation framework, or code, please cite the accompanying paper (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{openweb_event_admission_2026,
  title  = {When Inputs Receive No Score: Evaluating and Improving Open-Web Event Admission on the Complete Stream},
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
