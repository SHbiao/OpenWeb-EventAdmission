# When Do Large Language Models Help Open-Web Event Admission? Evidence Across Supervision and Inference Budgets

This repository provides the human-annotated benchmark metadata, frozen prediction caches, supervision-scaling and selective-routing artifacts, recorded GPU latency traces, and CPU reproduction suite accompanying the manuscript *"When Do Large Language Models Help Open-Web Event Admission? Evidence Across Supervision and Inference Budgets"*.

---

## 1. Research Question

> **When is invoking a large language model worthwhile for open-Web event admission under limited supervision and computational budgets?**

<p align="center">
  <img src="assets/fig1_task_definition.png" alt="Item-level event admission versus event mention linking" width="92%">
</p>

An earthquake report and a preparedness reminder can name the exact same event, yet only the standalone report supplies concrete event evidence suitable for downstream indexing, clustering, or timeline construction. Evaluating admission on the **complete incoming stream** exposes unrecoverable upstream score loss, asymmetric missingness risks, and sharp model-selection trade-offs as labeled data, call budgets, and distributions shift.

---

## 2. Main Findings

- **Task Distinctness & Natural-Stream Sparsity:** Across 1,944 human-annotated posts (499 admissible), qualified event records represent roughly 5% of natural Bluesky streams (`4.65%` Eval-Random, `4.86%` Temporal) and `2.86%` (`4/140`) of sampled Reddit replies, while diverging bidirectionally from CrisisLexT26 informativeness (`48/150 = 32.0%`) and co-triggered `EVENTX` event mentions (`82/122 = 67.2%` rejected).
- **Supervision Scaling:** With `N = 64` training labels plus a fixed 178-item calibration set, frozen LLM intermediate-layer probes (`LayerProbe`) outperform fine-tuned `DeBERTa-v3-base-FT` on three of four cohorts (`p_Holm <= 0.0360` under both empirical and plus-one sensitivity adjustment). As training supervision grows toward `N = 513`, compact fine-tuned encoders rapidly narrow the gap while requiring far less memory and compute.
- **Error Complementarity vs. Net Escalation Gain:** Two models making different errors does not imply that invoking the larger model will improve final decisions. Although `DeBERTa-v3-base-FT` and `LayerProbe` exhibit low error overlap (Jaccard `0.270–0.370`), blind replacement yields negative mean net correction across all four cohorts (`-9.7` to `-3.8` items). Matched-protocol hybrid cascades improve in-domain `Eval` F1 (`+2.53` to `+2.70 pp`) but show zero confirmed gains on shifted cohorts.
- **Online Budget Drift & Real GPU Trade-Offs:** Frozen `DEV Cal` quantile routers targeting a `30%` call budget drift by **`-25.6` to `+40.0 pp`** under shift. Single-stream cascades reduce mean latency on sparse streams (`-12.4%` to `-39.1%`) while degrading **P95 (`+6.8%` to `+16.0%`)** and **P99 (`+3.1%` to `+17.6%`)** tail latency on every cohort, and batched compact encoders run **`5.4x–22.2x`** faster at matched batch sizes than a live-timed hybrid LLM cascade.

---

## 3. Benchmark

Three strictly separated human-annotated resources span Twitter/X, Bluesky, and Reddit (`1,944` items total; `1,233` independently double-blind annotated and `711` core items single-annotated):

| Resource | Split / Subset | Total (`n`) | Double-Ann. | Single-Ann. | Admissible (`y=1`) | Pos. Rate |
|---|---|---:|---:|---:|---:|---:|
| **Core (`1,584`)** | `DEV Fit` (`data/core/dev_fit.jsonl`) | 513 | 190 | 323 | 123 | 23.98% |
| | `DEV Cal` (`data/core/dev_cal.jsonl`) | 178 | 178 | 0 | 60 | 33.71% |
| | `Eval` (`data/core/eval.jsonl`) | 564 | 314 | 250 | 185 | 32.80% |
| | `Temporal` (`data/core/temporal.jsonl`) | 329 | 191 | 138 | 16 | 4.86% |
| **External 1** | `CrisisLexT26` (`G=26` crises) | 180 | 180 | 0 | 105 | 58.33% |
| **External 2** | `RumourEval 2019 Reddit` (`G=65` threads) | 180 | 180 | 0 | 10 | 5.56% |
| **Grand Total** | **All 3 Platforms** | **1,944** | **1,233** | **711** | **499** | **25.67%** |

Annotation guidelines and inter-annotator agreement records are provided in [data/annotation_guidelines.md](data/annotation_guidelines.md) and [data/agreement.csv](data/agreement.csv).

---

## 4. Supervision Scaling

<p align="center">
  <img src="assets/fig2_supervision_scaling.png" alt="Supervision scaling curves across N=64..513" width="94%">
</p>

Nested training subsets `D_64 ⊂ D_128 ⊂ D_256 ⊂ D_513` (`results/ins_supervision_scaling/subset_manifest.csv`) are evaluated across three seeds (`20260928–20260930`) with fixed `DEV Cal` (`n = 178`). On `CrisisLexT26` at `N = 513`, `DeBERTa-v3-base-FT` achieves a `+5.57 pp` F1 point lead over `LayerProbe` (`n_min = 25/10,000`), sitting on the multiplicity boundary (`p_Holm = 0.0500` empirical vs. `0.0520` under plus-one sensitivity) with nearly identical AUROC (`-0.15 pp`, `p_Holm = 1.0`).

---

## 5. Selective Inference & Error Complementarity

<p align="center">
  <img src="assets/fig3_budget_routing.png" alt="Offline exact-budget routing curves" width="94%">
</p>

<p align="center">
  <img src="assets/fig4_error_complementarity.png" alt="Pairwise error complementarity" width="92%">
</p>

Artifacts in `results/ins_selective_routing/` and `results/ins_complementarity_and_hybrids/` separate offline exact-budget routing (`Protocol A`), online frozen-threshold transfer (`Protocol B`), pairwise Fix/Break/Net/Jaccard counts, and matched-protocol hybrid cascades (`RoB->LP`, `DeB->LP`, `RoB->DeB`, `BGE->LP`).

---

## 6. Hardware Measurements

<p align="center">
  <img src="assets/fig5_latency_frontier.png" alt="Single-checkpoint accuracy-latency trade-off via recorded execution routes" width="94%">
</p>

<p align="center">
  <img src="assets/fig6_tail_latency_batching.png" alt="Single-stream tail latency and live GPU batching throughput" width="92%">
</p>

All GPU timing archives (`results/ins_systems_latency/`) were collected GPU-resident with CUDA synchronization on one RTX 5060 Ti (16 GB VRAM, 72% memory cap, no CPU offloading). Live hybrid timings measure **model-and-routing latency** and pair with single-checkpoint (`seed = 20260928`, `Qwen2.5-7B`) CP performance **reconstructed from frozen scores using recorded GPU execution routes** (`latency_measurement_scope.csv`). Unbucketed `Qwen2.5-7B` standalone and `ConfCascade-Probe` runs at `BS = 8, 16` encountered honest OOM failures (`OOM_NO_CPU_OFFLOAD`) due to long-tail posts (`>4,096` tokens).

---

## 7. Complete Result Archive & Repository Navigation

In addition to the main INS V3.2 study artifacts (`results/ins_*`), all original-protocol benchmark, diagnostic, ablation, robustness, and per-backbone tables remain archived directly under `results/`:

| File | Scope & Contents |
|---|---|
| `results/main_results.csv`, `results/external_results.csv` | Complete-stream metrics (Retention, FPR, Precision, F1, AUROC, PR-AUC, McClish pAUC) across all 4 cohorts (original protocol) |
| `results/per_backbone_results.csv` | Per-backbone breakdowns across all 6 frozen open-weights LLMs (3.8B–14B) on all 4 cohorts |
| `results/paired_comparisons.csv` | 10,000-resample original-protocol paired bootstrap intervals (stratified core + cluster external) |
| `results/failure_states.csv` | Extraction `valid-empty` vs. `technical failure` conditional positive rates & Fisher exact tests |
| `results/layer_depth_profile.csv` | 7-depth (50%–100%) intermediate vs. final-layer linear probing curves across all 6 backbones |
| `results/cascade_ablation.csv`, `results/ood_guard_analysis.csv`, `results/tier0_early_rejection.csv` | 4-cohort component ablation (`LayerProbe` / `Full Ensemble` / `w/o OOD` / `ConfCascade-Probe`), 5-NN OOD guard audit, and Tier-0 early-rejection counts |
| `results/long_input_sensitivity.csv` | `Eval` sensitivity excluding the sole `>4,096`-token post `EA-CORE-1100` (`N=564 -> 563`) |
| `results/robustness.csv`, `results/double_agreed_bootstrap.csv` | 6-regime `Eval` IPW sensitivity, missing-score ranking representation, adjudicated-item exclusion, and `Double_Agreed_Only` bootstrap (`Eval` & `Temporal`) |
| `results/cleaning_robustness.csv` | Historical display-safety cleaning audit (`1,520 -> 1,584` pool across 12 core baselines; `-0.35` to `+0.43 pp` F1) |
| `results/same_source_drift.csv` | Same-source Bluesky cross-window drift (`Window 1 Eval-Random n=172` vs. `Window 2 Temporal n=329`) |
| `results/downstream_retrieval.csv`, `results/downstream_loss_decomposition.csv` | Controlled CrisisLexT26 candidate-filtering retrieval & relevant-document loss decomposition across 6 information types |
| `results/ins_selective_routing/p0_1_routing_correction_diff.json` | Exact before/after audit of the Protocol B online `OOD-aware Score` frozen `DEV Cal` offset fix (`C_cal = 123.0644`; online `Random` uses per-item `Bernoulli(b)`) |

---

## 8. Quick Start

```bash
pip install -r requirements.txt

# 1. Run full automated unit & logic test suite (core + INS V3.2)
pytest -q

# 2. Level A (Core + External): Recompute core/external tables & cascade ablations from frozen predictions
python scripts/reproduce.py --from-predictions
python scripts/reproduce_cascade_ablations.py

# 3. Level A (INS Study — Fast mode, ~5s): Recomputes all 96 scaling rows, ALL 672 Protocol-A & 672 Protocol-B routing rows (14-point grid) + single/batch/shuffle invariance,
#    all 16 complementarity rows, all 60 recorded-route Fig. 5 groups, batching ratios, and 80/80 Holm adjustments
python scripts/reproduce_ins_v3.py

# 4. Level A (INS Study — Full 80-row x 10,000 paired bootstrap from raw predictions, ~2-3 min CPU)
python scripts/reproduce_ins_v3.py --full-bootstrap
```

---

## 9. Reproduction Levels

Exact command-by-command recipes, required inputs, and verified vs. not-rerun boundaries are documented in [docs/reproduction.md](docs/reproduction.md):

- **Level A (CPU, Public Frozen Predictions & Scalar Scores — Verified):** Directly recomputes from shipped `.npz` predictions and scalar calibration archives: all 1,944-item denominators, all 96 CP supervision-scaling summary rows (`N = 64, 128, 256, 513`), offline exact-budget routing (`Protocol A`) and online frozen-threshold budget drift (`Protocol B`), all 16 pairwise Fix/Break/Net/Jaccard rows, all 60 recorded-route Figure 5 replay groups (including DEV Fit OOF combiner fitting and DEV Cal CP calibration) plus all 4 CP Pareto frontiers, GPU batching speedup ratios & OOM guards, and (with `--full-bootstrap`) all 80 × 10,000 paired bootstrap empirical + plus-one sensitivity Holm comparisons.
- **Level B (Feature-Level Refitting — `NOT RUN` in CPU Freeze):** Re-fits linear probes, OOF combiners, and Clopper–Pearson calibrators via `scripts/fit.py` once high-dimensional `BGE-M3` embeddings and frozen LLM hidden states are regenerated from hydrated texts.
- **Level C (Full Text Hydration, Fine-Tuning, LLM Inference & GPU Timing — `NOT RUN` in CPU Freeze):** Restores permitted social texts via native IDs / upstream corpora (`scripts/prepare_data.py`), runs LLM prefill/extraction (`scripts/run_inference.py`), fine-tunes compact encoders (`scripts/train_supervised_encoder.py`), and benchmarks live GPU latency (`scripts/benchmark_latency.py`).

---

## 10. Data Availability and Limitations

- Raw third-party social media texts are **not redistributed** (`"text": null` in all JSONL files); every item includes its `text_sha256` digest and native platform/corpus identifier for compliant hydration.
- Full fine-tuning of 568M-parameter `BGE-M3-FT` exceeded our 16 GB FP32 memory limit and was not executed (`NOT RUN`).
- All four evaluation cohorts were observed during benchmark construction prior to the supervision-scaling, routing, and hardware experiments; test labels were strictly excluded from all training, layer selection, calibration, and online routing cutoffs.
- README figure provenance (source vector PDF, export command, and SHA-256 digests) is recorded in [assets/ASSET_PROVENANCE.csv](assets/ASSET_PROVENANCE.csv).

---

## 11. License

Released under the [MIT License](LICENSE) for source code, evaluation scripts, tests, and configurations. Derived human annotation labels and guidelines are provided for academic research use; upstream social texts remain governed by their original platform terms and corpus licenses.

---

## 12. Citation

See [CITATION.cff](CITATION.cff) for structured citation metadata for the accompanying manuscript (currently in preparation for journal submission).
