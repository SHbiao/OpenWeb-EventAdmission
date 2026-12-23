# Benchmark Data Documentation

This directory contains the human-annotated benchmark metadata, gold binary event-admission labels, inter-annotator agreement statistics, and annotation guidelines for **OpenWeb-EventAdmission** (`1,944` total items across three independent resources).

## 1. Benchmark Inventory

| Resource | File | Split / Role | Items | Admitted (`1`) | Rejected (`0`) | Admission Rate | Distribution Policy |
|---|---|---|---:|---:|---:|---:|---|
| Core Benchmark | `core/dev_fit.jsonl` | Model fitting & OOD anchor | 513 | 123 | 390 | 23.98% | Dehydrated IDs + labels/metadata |
| Core Benchmark | `core/dev_cal.jsonl` | Operating-point calibration (`FPR <= 20%`) | 178 | 60 | 118 | 33.71% | Dehydrated IDs + labels/metadata |
| Core Benchmark | `core/eval.jsonl` | Multi-source in-domain evaluation | 564 | 185 | 379 | 32.80% | Dehydrated IDs + labels/metadata |
| Core Benchmark | `core/temporal.jsonl` | Independent cross-temporal Bluesky window | 329 | 16 | 313 | 4.86% | Dehydrated IDs + labels/metadata |
| **Core Subtotal** | `core/*.jsonl` | **Core benchmark** | **1,584** | **384** | **1,200** | **24.24%** | **1,057 Bluesky + 527 Twitter/X** |
| External (CrisisLexT26) | `external/crisislext26.jsonl` | Zero-adaptation external evaluation | 180 | 105 | 75 | 58.33% | Official corpus join keys + labels |
| External (RumourEval 2019) | `external/rumoureval_reddit.jsonl` | Zero-adaptation external evaluation | 180 | 10 | 170 | 5.56% | Official corpus join keys + labels |
| **Total** | — | **Three independent resources** | **1,944** | **499** | **1,445** | **25.67%** | **Human-annotated benchmark** |

> **Resource Independence:** The Core Benchmark (`1,584`), CrisisLexT26 (`180`), and RumourEval 2019 Reddit (`180`) are three strictly separated resources. External datasets are never used for model fitting, layer selection, OOD anchoring, or threshold calibration.

---

## 2. Canonical Text Verification Hash (`text_sha256`)

Every record stores a `text_sha256` digest computed directly from the exact frozen experimental input text using a single unified canonical normalization rule (`scripts/prepare_data.py:canonical_text_sha256`):

```python
norm = re.sub(r"\s+", " ", (text or "").strip()).lower()
sha256 = hashlib.sha256(norm.encode("utf-8")).hexdigest()
```

- **Frozen-input integrity:** Under this canonical rule, all `1,584 / 1,584` core frozen texts, `180 / 180` official CrisisLexT26 archive tweets, and `180 / 180` official RumourEval 2019 Reddit posts match `text_sha256` identically.
- **Live rehydration caveat:** Social media posts may be edited or deleted by their authors over time. `scripts/prepare_data.py` defaults to **strict mode** (blocking hash-mismatched posts from entering formal reproduction) and provides an optional `--research-mode` flag for exploratory work that retains changed posts flagged with `text_verified: false`.

---

## 3. File Schemas

### Core Benchmark (`data/core/*.jsonl`)

| Field | Type | Description |
|---|---|---|
| `id` | string | Stable public identifier (`EA-CORE-0001` .. `EA-CORE-1584`) |
| `split` | string | Split: `dev_fit`, `dev_cal`, `eval`, or `temporal` |
| `platform` | string | Source platform: `Bluesky` or `Twitter/X` |
| `source_stratum` | string | Sampling stratum: `Random`, `Topic`, `Challenge`, or `Storyline` |
| `collection_window` | string | Fine-grained collection batch or storyline cohort (`Bluesky_Window1_2026-10-04`, `Bluesky_Window2_2026-10-06`, `Bluesky_Search_2026-09-22_28`, `Bluesky_Search_2026-09-29`, `Twitter_Topic_2026-09-14_21`, and seven storyline groups: `Twitter_Storyline_HardPool`, `Twitter_Storyline_Qatar2022`, `Twitter_Storyline_Starship2023`, `Twitter_Storyline_VisionPro2023`, `Twitter_Storyline_CrowdStrike2024`, `Twitter_Storyline_EUAIAct2024`, `Twitter_Storyline_USA2026`) |
| `source_id` | string | Native platform identifier: AT-URI (`at://did:plc:...`) for Bluesky; numeric Tweet ID for Twitter/X |
| `published_utc` | string | ISO-8601 timestamp (or `"unknown"` when unavailable) |
| `is_reply` / `is_quote` / `has_media` | bool | Structural post metadata used in `BGE-M3` and LLM prompts |
| `language` | string | Language code (`en`) |
| `text_sha256` | string | Canonical SHA-256 verification digest |
| `admission_label` | int | Human gold binary label (`1` = Admit, `0` = Reject) |
| `text` | string / null | `null` in the public release; reconstructed locally into gitignored `local_data/` |

### External Benchmarks (`data/external/{crisislext26,rumoureval_reddit}.jsonl`)

Both external files include `id`, `dataset`, `platform`, `cluster_id`, `source_id`, frozen structural metadata (`published_utc`, `is_reply`, `is_quote`, `has_media` — where CrisisLexT26 uses the frozen fixed field defaults `published_utc="unknown"`, `is_reply=false`, `is_quote=false`, `has_media=false` without model-visible missing-metadata mask features; the RumourEval 2019 Reddit sampled subset spans `2009–2018` verified from native `created_utc` timestamps), original task labels (`orig_informativeness`, `orig_info_type`, `orig_info_source` for CrisisLexT26; `source_split`, `item_role`, `orig_sdqc`, `orig_veracity` for RumourEval 2019 Reddit), `sampling_prob`, `text_sha256`, `admission_label`, and `text: null`.

---

## 4. Order-Independent Local Reconstruction

`scripts/prepare_data.py` merges platforms independently and preserves already-verified records regardless of execution order. All reconstructed text is written to the gitignored `local_data/` directory:

```bash
# Bluesky (public unauthenticated AT Protocol AppView API)
python scripts/prepare_data.py --hydrate-bluesky --out-dir local_data/

# Twitter/X (from authorized local hydrated JSONL with tweet_id/source_id and text)
python scripts/prepare_data.py --join-twitter-jsonl /path/to/hydrated_tweets.jsonl --out-dir local_data/

# External CrisisLexT26 (https://crisislex.org/data-collections.html)
python scripts/prepare_data.py --join-crisislex /path/to/CrisisLexT26 --out-dir local_data/

# External RumourEval 2019 Reddit (https://doi.org/10.6084/m9.figshare.8845580, CC BY 4.0)
python scripts/prepare_data.py --join-rumoureval /path/to/rumoureval2019 --out-dir local_data/

# Verify canonical hashes across all splits
python scripts/prepare_data.py --verify-dir local_data/
```

---

## 5. Inter-Annotator Agreement (`data/agreement.csv`)

- **Core Planned Double Cohort (`n = 776`)**: Raw agreement `94.33%`, Cohen's $\kappa = 0.8503$ (95% CI `[0.8059, 0.8905]`).
- **Core Supplemental Audit (`DEV Fit`, `n = 97`)**: Raw agreement `90.72%`, Cohen's $\kappa = 0.7543$ (95% CI `[0.5894, 0.8923]`).
- **CrisisLexT26 (`n = 180`)**: Raw agreement `91.11%`, Cohen's $\kappa = 0.8194$ (95% CI `[0.7329, 0.8984]`), Gwet's AC1 = `0.8253`.
- **RumourEval 2019 Reddit (`n = 180`)**: Raw agreement `98.33%`, Cohen's $\kappa = 0.8335$ (95% CI `[0.5714, 1.0000]`), Gwet's AC1 = `0.9815`.
- **External Combined (`n = 360`)**: Raw agreement `94.72%`, Cohen's $\kappa = 0.8767$ (95% CI `[0.8197, 0.9268]`), Gwet's AC1 = `0.9078`.

---

## 6. Upstream Dataset Citations

- **CrisisLexT26**: Olteanu, A., Vieweg, S., & Castillo, C. (2015). What to Expect When the Unexpected Happens: Social Media Communications Across Crises. *CSCW 2015*.
- **RumourEval 2019**: Gorrell, G., Kochkina, E., Liakata, M., Aker, A., Zubiaga, A., Bontcheva, K., & Derczynski, L. (2019). SemEval-2019 Task 7: RumourEval, Determining Rumour Veracity and Support for Rumours. *SemEval 2019*.

- **EVENTX Reference Models**: Iqbal, F. S., Dutt, R., Das, S., Verma, A., & Ray Choudhury, S. (2026). Evaluating Multi-Dimensional Generalization of Large Language Models in Temporal Extraction Tasks. *Findings of the Association for Computational Linguistics: IJCNLP-AACL 2026*, pp. 605–629 (DOI: `10.18653/2026.findings-aacl.32`; pinned weights `mdg-nlp/RoBERTa-eventx-recognition-sentence` and `mdg-nlp/T5-eventx-recognition-sentence`).
