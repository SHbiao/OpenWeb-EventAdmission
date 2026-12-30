# When Do Large Language Models Help Open-Web Event Admission? Evidence Across Supervision, Adaptation, and Inference Budgets

This repository provides the human-annotated benchmark metadata, frozen prediction caches, supervision-scaling and strict-budget QLoRA artifacts, selective-routing and error-complementarity analyses, CUDA-synchronized GPU latency traces, and CPU reproduction suite accompanying the manuscript *"When Do Large Language Models Help Open-Web Event Admission? Evidence Across Supervision, Adaptation, and Inference Budgets"*.

---

## 1. Research Question

> **When is invoking a large language model worthwhile for open-Web event admission across supervision, adaptation, call budgets, and hardware constraints?**

<p align="center">
  <img src="assets/fig1_task_definition.png" alt="Item-level event admission versus event mention linking" width="92%">
</p>

An earthquake dispatch and a preparedness reminder can name the exact same event, yet only the standalone dispatch supplies concrete event evidence suitable for downstream indexing, clustering, or timeline construction. Evaluating admission on the **complete incoming stream** exposes unrecoverable upstream score loss, asymmetric missingness risks, and sharp trade-offs across frozen probing, parameter-efficient fine-tuning, compact encoders, and selective cascading as supervision, call budgets, and distributions shift.

---

## 2. Key Empirical Findings

- **Task Distinctness & Natural-Stream Sparsity:** Across 1,944 human-annotated posts (499 admissible), qualified event records account for roughly 5% of natural Bluesky streams (`4.65%` Eval-Random, `4.86%` Temporal) and `2.86%` (`4/140`) of sampled Reddit replies, while diverging bidirectionally from CrisisLexT26 informativeness (`48/150 = 32.0%`) and co-triggered `EVENTX` event mentions (`82/122 = 67.2%` rejected).
- **Supervision Scaling, Fixed-Budget Reallocation & Strict-Budget QLoRA:** Under `N = 64` training examples plus a fixed 178-item calibration set (`64/178`, `242` total labeled), 6-LLM frozen intermediate-layer probes (`LayerProbe`) and strict-budget 4-bit QLoRA on `Qwen2.5-7B-Instruct` achieve Holm-confirmed F1 gains over fine-tuned `DeBERTa-v3-base-FT` on three of four cohorts (`p_Holm <= 0.0360` and `<= 0.0088`), while compact encoders close the gap as training labels grow toward `N = 513`. Reallocating the **exact same 242 labeled posts** to `180/62` (`results/v35_supplementary/`) eliminates all six compact-encoder low-shot collapses and leaves **zero** Holm-confirmed CP F1 gaps across all four cohorts (with compact encoders edging ahead descriptively on `CrisisLexT26`: `67.77%`/`68.97%` vs. `64.25%`), while frozen `LayerProbe` retains Holm-confirmed AUROC ranking leads over `DeBERTa-v3-base-FT` on `Eval` (`+3.28 pp`) and `CrisisLexT26` (`+9.02 pp`) and lower cross-seed F1 dispersion. Meanwhile, `Qwen2.5-7B QLoRA` yields positive point differences over same-backbone `LayerProbe` across all 8 F1 cells (`N ∈ {64, 513}`, mean `+3.32 pp`, range `+0.33` to `+6.68 pp`) without Holm-confirmed gains (`p_Holm,emp >= 0.5312`, `p_Holm,sens >= 0.5343`; across all 16 F1/AUROC tests `>= 0.2010 / 0.2040`), requires ~24 minutes of GPU training per seed at `N = 513` (`8.99 GiB` peak training VRAM), and amplifies crisis-domain false-positive overshoot (`53.78%` CP FPR on `CrisisLexT26`).
- **Error Complementarity vs. Selective Escalation:** Despite low error overlap between fine-tuned `DeBERTa-v3-base-FT` and `LayerProbe` (Jaccard `0.270–0.370`), blind replacement yields negative net correction on every cohort (`-9.7` to `-3.8` items). Actual call rates under fixed online quantile thresholds targeting a `30%` budget drift by **`-25.6` to `+40.0 pp`** under shift, and matched-protocol hybrid cascades confirm F1 gains only in-domain (`+2.53` to `+2.70 pp` on `Eval`), remaining unconfirmed across all three shifted cohorts.
- **Tail Latency, Unified Batching & Long-Post Isolation:** On one `16 GiB` RTX 5060 Ti, `ConfCascade-Probe` reduces single-stream mean latency relative to standalone `LayerProbe` on `Eval` (`-12.4%`), `Temporal` (`-39.1%`), and `Reddit` (`-21.0%`) while increasing mean latency by `+5.1%` on `CrisisLexT26`, yet worsens **95th-percentile (P95: `+6.8%` to `+16.0%`)** and **99th-percentile (P99: `+3.1%` to `+17.6%`)** tail latency relative to standalone `LayerProbe` across all four cohorts. Under our unified standalone four-model GPU benchmark (`BS=1` overall means across 1,253 items: `7.68 ms` `RoBERTa-FT`, `14.21 ms` `DeBERTa-FT`, `168.25 ms` `Qwen2.5-7B-LayerProbe`, `207.98 ms` `Qwen2.5-7B-QLoRA`), isolating the **11/893 (`1.23%`) posts exceeding 512 model input tokens** at `BS=1` (`results/v35_supplementary/long_post_isolation_gpu.csv`) eliminates **every** `BS=8` and `BS=16` OOM failure for both standalone `Qwen2.5-7B LayerProbe` and unmerged `QLoRA`, cuts `LayerProbe` `BS=8` peak VRAM by `41.6%` (`9.888 → 5.770 GiB`), and raises same-model throughput by `+19.6%` for `LayerProbe` (`5.902 → 7.061 items/s`) and `+41.6%` for `QLoRA` (`3.806 → 5.390 items/s`), yet standalone compact encoders remain far lighter and faster under batched execution.

---

## 3. Benchmark

Three strictly separated human-annotated resources span Twitter/X, Bluesky, and Reddit (`1,944` unique posts; `1,233` independently double-blind annotated and `711` core items single-annotated):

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

## 4. Controlled Experimental Design, Supervision Scaling & QLoRA

<p align="center">
  <img src="assets/fig2_experimental_design.png" alt="Controlled experimental design across shared inputs, nested supervision budgets, three model paths, and complete-stream evaluation" width="94%">
</p>

<p align="center">
  <img src="assets/fig2_supervision_scaling.png" alt="Supervision scaling curves across N=64..513 including strict-budget Qwen2.5-7B QLoRA" width="94%">
</p>

Nested training subsets `D_64 ⊂ D_128 ⊂ D_256 ⊂ D_513` (`results/ins_supervision_scaling/subset_manifest.csv`) are evaluated across three seeds (`20260928–20260930`) with fixed `DEV Cal` (`n = 178`, strict total labeled budgets `242 / 306 / 434 / 691`). `Qwen2.5-7B-Instruct` 4-bit QLoRA uses `AutoModelForCausalLM` (`CAUSAL_LM`, full-vocabulary next-token cross-entropy toward `yes`/`no`, first-token logit difference, original chat prompt with 4,096-token head-3,584+tail-512 truncation, effective batch size 8, linear warmup-decay). For `N ∈ {64, 128, 256}`, every `(N, seed)` independently executes 3-fold `StratifiedGroupKFold` inner CV strictly inside its own `D_{N, seed}` (`epochs ∈ {3, 5}` for `N ∈ {64, 128}`; `{2, 3, 4}` for `N = 256`); for `N = 513`, 3-fold CV over `{2, 3, 4}` runs once on full `D_513` and is shared across all three training seeds (`results/qlora_study/qlora_budget_verification.csv`). Same-backbone `Direct` comparisons refit their 1-D calibration head strictly inside each `D_{N, seed}`.

---

## 5. Selective Routing & Error Complementarity

<p align="center">
  <img src="assets/fig3_budget_routing.png" alt="Offline exact-budget routing curves" width="94%">
</p>

<p align="center">
  <img src="assets/fig4_error_complementarity.png" alt="Pairwise error complementarity" width="92%">
</p>

Artifacts in `results/ins_selective_routing/` and `results/ins_complementarity_and_hybrids/` separate offline exact-budget routing (`Protocol A`), online frozen-threshold transfer (`Protocol B`), pairwise Fix/Break/Net/Jaccard counts, and matched-protocol hybrid cascades (`RoB->LP`, `DeB->LP`, `RoB->DeB`, `BGE->LP`).

---

## 6. Hardware Measurements (Main Fig. 5 & SI Fig. S4)

<p align="center">
  <img src="assets/figS4_latency_frontier_2x2.png" alt="Single-checkpoint accuracy-latency trade-off via recorded execution routes (2x2 SI Fig. S4)" width="94%">
</p>

<p align="center">
  <img src="assets/fig6_tail_latency_batching.png" alt="Single-stream tail latency and live GPU batching throughput (Main Fig. 5)" width="92%">
</p>

All GPU timing archives (`results/ins_systems_latency/` and `results/qlora_study/`) were collected GPU-resident with CUDA synchronization on one RTX 5060 Ti (`16 GiB` VRAM, 72% memory cap, zero CPU offloading; all memory values in binary `GiB = bytes / 1024^3`). In addition to 30,072 full-decision cascade timings, live single-checkpoint hybrid routes, and co-resident batching, `results/qlora_study/` archives our **unified standalone four-model benchmark** (`RoBERTa-base-FT`, `DeBERTa-v3-base-FT`, `Qwen2.5-7B-LayerProbe`, and `Qwen2.5-7B-QLoRA` in isolated subprocesses with live tokenization inside the timing window) together with the full 1,253-item `Qwen2.5-7B LayerProbe` numerical parity audit.

---

## 7. Complete Result Archive & Repository Navigation

| Directory / File | Scope & Contents |
|---|---|
| `results/main_results.csv`, `results/external_results.csv`, `results/per_backbone_results.csv` | Complete-stream metrics (Retention, FPR, Precision, F1, AUROC, PR-AUC, McClish pAUC) across all 4 cohorts and all 6 frozen open-weights LLMs (3.8B–14B) |
| `results/paired_comparisons.csv`, `results/failure_states.csv`, `results/layer_depth_profile.csv` | 10,000-resample paired bootstrap intervals, extraction `valid-empty` vs. `technical failure` conditional positive rates, and 7-depth (50%–100%) probing profiles |
| `results/cascade_ablation.csv`, `results/ood_guard_analysis.csv`, `results/tier0_early_rejection.csv` | 4-cohort cascade component ablation, 5-NN OOD guard counts, and Tier-0 early-rejection audit |
| `results/downstream_retrieval.csv`, `results/downstream_loss_decomposition.csv` | Controlled `CrisisLexT26` candidate-filtering retrieval and relevant-document loss decomposition across 6 crisis information types |
| `results/robustness.csv`, `results/long_input_sensitivity.csv`, `results/cleaning_robustness.csv`, `results/same_source_drift.csv` | IPW sensitivity, missing-score ranking encodings, long-input exclusion, cleaning stability, double-agreed bootstrap, and same-source Bluesky drift |
| `results/ins_supervision_scaling/`, `results/ins_selective_routing/`, `results/ins_complementarity_and_hybrids/`, `results/ins_systems_latency/` | 3-seed supervision scaling, 14-point offline/online routing, pairwise Fix/Break/Net/Jaccard complementarity, hybrid cascades, and GPU latency/batching archives |
| `results/qlora_study/` | Strict per-`(N, seed)` QLoRA inner-CV & budget verification, 96-row QLoRA & matched-`N` Direct predictions, per-seed breakdowns across all models, dedicated 48-row paired bootstrap Holm ledger, unified standalone 4-model GPU benchmark, and 1,253-item `LayerProbe` parity audit |
| `results/v35_supplementary/` | Fixed 242-item budget reallocation (`64/178` vs. `180/62` manifest, 6-LLM & compact-encoder predictions, 3-seed summaries, 48-row paired gap & gap-change bootstrap Holm ledger), paired unbucketed vs. `>512`-token long-post isolation GPU benchmark, anonymous `Eval` double-annotation subset indicators (`564/314/291`) and stability table, non-Qwen 4-backbone `N=64` descriptive check, and reading-aid translation provenance metadata |

---

## 8. Quick Start (CPU Reproduction)

```bash
pip install -r requirements.txt

# 1. Run full automated unit & logic test suite (including strict QLoRA supervision-budget assertions)
pytest -q

# 2. Recompute core/external complete-stream tables & 7,518-decision cascade ablations
python scripts/reproduce.py --from-predictions
python scripts/reproduce_cascade_ablations.py

# 3. Recompute supervision scaling, 14-point offline/online routing + invariance,
#    error complementarity, 60 recorded-route replay groups, batching ratios, and 80/80 Holm tests (~5s)
python scripts/reproduce_ins_v3.py

# 4. Recompute strict QLoRA budget verification, 96 QLoRA + 96 matched-N Direct replay rows,
#    48/48 dedicated QLoRA Holm adjustments, and unified 4-model GPU/parity checks (~2s)
python scripts/reproduce_qlora_study.py

# 5. Recompute fixed 242-budget reallocation (64/178 vs 180/62), paired >512-token long-post
#    isolation parity, expanded Eval 564/314/291 stability, and non-Qwen N=64 checks (~2s)
python scripts/reproduce_v35_studies.py

# 6. Optional: Full 10,000-resample paired bootstrap recomputation from raw prediction arrays
python scripts/reproduce_ins_v3.py --full-bootstrap
python scripts/reproduce_qlora_study.py --full-bootstrap
python scripts/reproduce_v35_studies.py --full-bootstrap
```

GPU training, inference, and benchmarking entry points (`scripts/prepare_data.py`, `scripts/run_inference.py`, `scripts/fit.py`, `scripts/train_supervised_encoder.py`, `scripts/train_qlora_strict_cv.py`, `scripts/benchmark_latency.py`, `scripts/benchmark_unified_4model_gpu.py`, and `scripts/benchmark_long_post_isolation.py`) are documented with exact CLI flags, input/output handoffs, and Level A / Interface-Tested / `NOT RUN` scope in [docs/reproduction.md](docs/reproduction.md).

---

## 9. Data Availability and Limitations

- Raw third-party social media texts are **not redistributed** (`"text": null` in all JSONL files); every item includes its canonical `text_sha256` digest and native platform/corpus identifier for compliant hydration. All formal local verification and training loaders strictly enforce ID ordering, canonical `text_sha256`, structural metadata, and canonical `admission_label` parity.
- Optional full-parameter fine-tuning of 568M-parameter `BGE-M3-FT` exceeded our `65%` (`10.35 GiB`) host VRAM safety cap under FP32 AdamW (`micro_batch_size=2`, gradient checkpointing, `foreach=False`) and was omitted (`NOT RUN`).
- Local literal Chinese reading-aid translations displayed alongside authoritative English posts during human annotation were generated by 4-bit NF4 `Qwen2.5-7B-Instruct` (never used for sampling or automated judgment; provenance metadata in `results/v35_supplementary/translation_provenance_audit.json`).
- All four evaluation cohorts were observed during benchmark construction prior to the supervision-scaling, 242-budget reallocation, QLoRA, routing, and hardware experiments; test labels were strictly excluded from all splitting, training, inner-CV, layer selection, calibration, routing, and scheduling steps.
- README figure provenance (source vector PDF, export command, and SHA-256 digests) is recorded in [assets/ASSET_PROVENANCE.csv](assets/ASSET_PROVENANCE.csv).

---

## 10. License and Citation

Released under the [MIT License](LICENSE) for source code, evaluation scripts, tests, and configurations. Derived human annotation labels and guidelines are provided for academic research use; upstream social texts remain governed by their original platform terms and corpus licenses.

Structured citation metadata is provided in [CITATION.cff](CITATION.cff):

```bibtex
@misc{zhou2026openwebeventadmission,
  title  = {When Do Large Language Models Help Open-Web Event Admission? Evidence Across Supervision, Adaptation, and Inference Budgets},
  author = {Zhou, Shengqi and Liu, Zhigang and Zhu, Wenxiang and Du, Boyong and Yang, Kairui and Huang, Haicheng and Bu, Weijian},
  year   = {2026},
  url    = {https://github.com/SHbiao/OpenWeb-EventAdmission}
}
```
