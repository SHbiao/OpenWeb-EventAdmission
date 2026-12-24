# Methodology and Complete-Stream Evaluation Protocol

This document summarizes the complete-stream evaluation framework, baseline architectures, **LayerProbe**, **ConfCascade**, and operating-point calibration rules implemented in `src/`.

## 1. Complete-Stream Evaluation Framework

Candidate-dependent systems (e.g., extraction pipelines or mention detectors) may produce no continuous score when no candidate span is extracted or formatting fails. Evaluating ranking metrics solely on scored subsets introduces **scored-population selection bias** and conceals upstream positive loss.

Under our complete-stream protocol (`src/evaluation/metrics.py`):

1. **Fixed denominator:** Retention, FPR, Precision, F1, Accuracy, Filter Rate, and score coverage are evaluated over the full incoming stream $N$.
2. **Explicit score availability & loss decomposition:** For continuous-score policies, we report overall, positive, and negative score coverage alongside upstream positive loss ($U_A$, unscored positives) and decision-stage positive loss ($D_A$, scored positives rejected by the threshold), enforcing the exact fail-closed identity $\text{Total Missed} = U_A + D_A$. Binary-only policies (`scores=None`) report `null` for coverage and ranking fields rather than inferring 100% coverage.
3. **Fail-closed ranking:** Unscored inputs are never dropped; complete-stream AUROC and standardized partial AUROC ($\text{pAUC}_{0.20}$) rank unscored inputs strictly below all finite scores (`-1e30` tie), and PR-AUC uses a strict lower floor (`min(finite) - 10.0`).
4. **Failure-state decomposition:** Extraction outcomes partition into `VALID_SCORE`, `VALID_EMPTY` (valid empty JSON `[]`), and `TECH_FAILURE` (`INVALID_JSON`, `INVALID_SCHEMA`, `INVALID_SPANS`, `MODEL_ERROR`, or `NON_FINITE_LOGIT`).

---

## 2. Frozen Backbones and Feature Representation

Six frozen open-weights LLMs (`Qwen2.5-7B-Instruct`, `Mistral-7B-Instruct-v0.3`, `Phi-4-mini-instruct`, `GLM-4-9B-Chat`, `Qwen3-14B` non-thinking mode, and `Gemma3-12B-IT` via `AutoModelForImageTextToText` and `gemma3_user_merge`) run under 4-bit NF4 double quantization (`bfloat16` compute dtype; `configs/models.json`).

- **BGE-M3 + LR & TF-IDF + LR:** Both standalone non-LLM baselines encode `body + "\nis_reply_{is_reply} is_quote_{is_quote} has_media_{has_media}"`. In the formal baseline pipeline (`DEV Fit`, $n=513$), both underwent 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20260928)` grid search over `C ∈ {0.01, 0.1, 1.0, 10.0}` and `class_weight ∈ {None, "balanced"}` optimizing `roc_auc` (grouped by `document_group_id`), selecting `C = 0.01, class_weight = None` for `BGE-M3 + LR` (`BAAI/bge-m3`, `max_length=8192`, CLS pooling, L2 normalization, `StandardScaler`) and `C = 1.0, class_weight = "balanced"` for `TF-IDF + LR` (`ngram_range=(1,2)`, `min_df=2`, `max_features=10000`, `sublinear_tf=True`). Subsequent `ConfCascade` runs reused the frozen `BGE-M3 + LR` configuration (`C = 0.01, class_weight = None`) without re-tuning, and the public `scripts/fit.py` refits using this frozen selected hyperparameter for deterministic Level-B reproduction.
- **Fine-Tuned Supervised Encoders (Supplementary V5 Baselines):** Full-parameter supervised fine-tuning of pinned `microsoft/deberta-v3-base`, `FacebookAI/roberta-base`, and `BAAI/bge-m3` (`max_length=512`, identical text + structural flag format) using 5-fold `StratifiedGroupKFold` CV strictly on `DEV Fit` (`lr ∈ {1e-5, 2e-5, 3e-5}`, `epochs ∈ {2, 3, 5}`, `AdamW`, `weight_decay=0.01`, `warmup_ratio=0.10`, effective batch size 16), retraining three pre-specified seeds (`20260928, 20260929, 20260930`) on full `DEV Fit`, and calibrating both Nominal and CP operating points strictly on `DEV Cal`.
- **Direct (with supervised univariate score calibration), Extraction, Mask-Fusion, State-Fusion, Margin-Router:** `Direct` elicits zero-shot Yes/No first-token log-odds, standardizes finite values on `DEV Fit`, fits a 1-D L2 logistic mapping (`C = 1.0`, positive slope across all 6 backbones, preserving finite-score ranking), and selects its operating point on `DEV Cal`. Extraction and fusion heads are likewise fit strictly on `DEV Fit` (`n = 513`, `C = 1.0`, `lbfgs`) and calibrated on `DEV Cal` (`n = 178`).

---

## 3. LayerProbe

**LayerProbe** (`src/layerprobe/probe.py`) reads final-token residual hidden states during the single-pass `Direct` prefill:

- Seven candidate layers spanning 50%–100% depth are evaluated via 5-fold stratified CV AUROC on `DEV Fit` (`C ∈ {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0}`), using per-fold `StandardScaler` after float32 row-wise L2 normalization and exact tie-breaking `(round(cv_auroc, 6), -C, layer_num)`.
- `Gemma3-12B` hidden states are cast directly to `float32` without `float16` intermediate storage and checked for finite values on both standard and truncated (`head 3584 + tail 512` for `>4,096` tokens) branches.

---

## 4. ConfCascade and Calibration

**ConfCascade** (`src/confcascade/`) coordinates fast early rejection with FPR-calibrated Tier-1 escalation:

1. **5-NN Cosine OOD Guard:** Anchored to unit-normalized `DEV Fit` `BGE-M3` embeddings (self excluded via diagonal `-2.0`); $\tau_{\text{OOD}} = 0.471741$ is the 95th percentile of leave-one-out distances.
2. **Early Rejection & OOF Score Fusion:** $\tau_{\text{reject}} = -4.420742$ is fixed at the midpoint of the lowest two in-domain `DEV Cal` positive `BGE-M3` scores. Escalated items combine Tier-0 and Tier-1 scores via a 2-feature logistic combiner (`C = 1.0`) trained strictly on leak-free 5-fold `DEV Fit` out-of-fold predictions (`BGE OOF` + `LayerProbe OOF` or `State-Fusion OOF`).
3. **Operating-Point Calibration (`DEV Cal`, $n_{\text{neg}} = 118$):**
   - **Nominal (`Nom`):** Empirical $\text{FPR} \le 0.20$ (`max_fp = 23`), maximizing `(cal_TP, -cal_FP, threshold)`.
   - **Clopper-Pearson (`CP`):** Exact one-sided $(1-\delta)$ upper bound $\le 0.20$ at $\delta = 0.15$ applied to the complete-stream cascade score over all `118` `DEV Cal` negatives (`max_fp = 18`, exact UCB = `19.4445%` $\approx 19.44\%$). Tier-0 early rejection is an empirical gate without an independent finite-sample recall guarantee, and CP bounds assume exchangeability with `DEV Cal` rather than guaranteeing FPR under domain shift.

---

## 5. Statistical Inference

- **Core splits (`Eval`, `Temporal`):** `platform × source` stratified paired document bootstrap (`B = 10,000`, `seed = 20260928`) sharing identical resampled document indices across all six backbones.
- **External splits (`CrisisLexT26`, `RumourEval 2019 Reddit`):** Paired cluster bootstrap (`B = 10,000`, `seed = 20260928`) resampling over 26 crisis events or 65 discussion threads, explicitly reporting zero-positive draws without imputing undefined metrics.
