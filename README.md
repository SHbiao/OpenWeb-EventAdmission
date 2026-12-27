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
- **Supervision Scaling & Strict-Budget QLoRA:** With `N = 64` training examples plus a fixed 178-item calibration set (`242` total labeled), both 6-LLM frozen intermediate-layer probes (`LayerProbe`) and strict-budget 4-bit QLoRA on `Qwen2.5-7B-Instruct` outperform fine-tuned `DeBERTa-v3-base-FT` on three of four cohorts (`p_Holm <= 0.0360` and `<= 0.0088`). As training labels grow toward `N = 513`, compact fine-tuned encoders narrow the accuracy gap; meanwhile, QLoRA yields **zero** Holm-confirmed improvements over same-backbone `Qwen2.5-7B LayerProbe` across all 16 tested comparisons (`p_Holm,sens >= 0.2040`), requires ~24 minutes of GPU training per seed at `N = 513` (`8.99 GiB` peak training VRAM), and amplifies crisis-domain false-positive overshoot (`53.78%` CP FPR on `CrisisLexT26`).
- **Error Complementarity vs. Selective Escalation:** Low error overlap between fine-tuned `DeBERTa-v3-base-FT` and `LayerProbe` (Jaccard `0.270–0.370`) coexists with negative blind net correction on every cohort (`-9.7` to `-3.8` items). Online frozen quantile routers targeting a `30%` call budget drift by **`-25.6` to `+40.0 pp`** under shift, and matched-protocol hybrid cascades confirm F1 gains only in-domain (`+2.53` to `+2.70 pp` on `Eval`), not on the three shifted cohorts.
- **Tail Latency & Unified GPU Batching:** On one `16 GiB` RTX 5060 Ti, single-stream cascades cut average latency on sparse streams (`-12.4%` to `-39.1%`) yet worsen **P95 (`+6.8%` to `+16.0%`)** and **P99 (`+3.1%` to `+17.6%`)** tail latency across all four cohorts. Under our unified standalone four-model GPU benchmark (`BS=1` overall means across 1,253 items: `7.68 ms` `RoBERTa-FT`, `14.21 ms` `DeBERTa-FT`, `168.25 ms` `Qwen2.5-7B-LayerProbe`, `207.98 ms` `Qwen2.5-7B-QLoRA`), `RoBERTa-base-FT` (`695.1 items/s` at `BS=16`, `0.44 GiB`) and `DeBERTa-v3-base-FT` (`211.6 items/s` at `BS=8`, `1.41 GiB`) outpace standalone `Qwen2.5-7B-LayerProbe` (`6.4 items/s` at `BS=8`, `9.89 GiB`, OOM at `BS=16`) by `108.6x` and `33.0x` (and `Qwen2.5-7B-QLoRA`, `4.8 items/s` at `BS=1`, OOM at `BS=8, 16`, by `146.0x` and `44.4x`), while live hooked `Qwen2.5-7B-LayerProbe` matches archived frozen predictions across all `1,253/1,253` test items (`max |Δs| = 3e-8`, `0` decision flips).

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

## 4. Supervision Scaling & Same-Backbone QLoRA Adaptation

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

## 6. Hardware Measurements

<p align="center">
  <img src="assets/fig5_latency_frontier.png" alt="Single-checkpoint accuracy-latency trade-off via recorded execution routes" width="94%">
</p>

<p align="center">
  <img src="assets/fig6_tail_latency_batching.png" alt="Single-stream tail latency and live GPU batching throughput" width="92%">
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

# 5. Optional: Full 10,000-resample paired bootstrap recomputation from raw prediction arrays
python scripts/reproduce_ins_v3.py --full-bootstrap
python scripts/reproduce_qlora_study.py --full-bootstrap
```

GPU training, inference, and benchmarking entry points (`scripts/train_supervised_encoder.py`, `scripts/train_qlora_strict_cv.py`, `scripts/run_inference.py`, `scripts/benchmark_latency.py`, and `scripts/benchmark_unified_4model_gpu.py`) are documented in [docs/reproduction.md](docs/reproduction.md).

---

## 9. Data Availability and Limitations

- Raw third-party social media texts are **not redistributed** (`"text": null` in all JSONL files); every item includes its canonical `text_sha256` digest and native platform/corpus identifier for compliant hydration.
- Full-parameter fine-tuning of 568M-parameter `BGE-M3-FT` exceeded our `16 GiB` FP32 memory cap and was omitted (`NOT RUN`).
- All four evaluation cohorts were observed during benchmark construction prior to the supervision-scaling, QLoRA, routing, and hardware experiments; test labels were strictly excluded from all training, inner-CV, layer selection, calibration, and routing steps.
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
