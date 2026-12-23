# Item-Level Event Admission Annotation Guidelines (`WEB-TEXT-ADMISSION-v2.1-CLARIFIED`)

This document is the faithful English public specification of the operational binary annotation guideline (`WEB-TEXT-ADMISSION-v2.1-CLARIFIED`) used to annotate both the 1,584-item core benchmark and the 360-item external evaluation cohorts.

---

## 1. Displayed-Evidence Boundary and Core Principles

1. **Judge strictly from displayed content**: Annotators read only the displayed post body, publication timestamp (`published_utc`), and structural flags (`is_reply`, `is_quote`, `has_media` when available). Annotators **must not** open external links, search the Web, view parent or quoted posts not shown in the text, inspect attached images or videos, or invoke external AI tools for translation, analysis, or label suggestions.
2. **Authoritative text and reading aid**: The original English post text is the authoritative basis for every judgment. On the annotation interface, a uniform literal native-language translation was displayed alongside the English post strictly as a contextual reading aid; whenever any translation ambiguity arose, annotators resolved it from the original English text and recorded a note when appropriate.
3. **Independent human judgment**: All labels and disagreement adjudications were produced independently by human annotators in randomized blind queues, without consulting other annotators prior to submission, without viewing prior or native dataset labels, and without model-generated label recommendations.
4. **Binary label definitions (no default label)**:
   - **`ADMISSIBLE` (`1`)**: The displayed text presents at least one identifiable real-world concrete event, action, change, outcome, institutional act, or explicit event reference as **one of its main pieces of information**, making the post suitable to enter downstream event organization.
   - **`REJECT` (`0`)**: The displayed text does not satisfy the admission condition above—for example, it lacks a concrete target event, mentions an event only as incidental background or general discussion, consists solely of wishes, predictions, or abstract advice, or omits necessary referents/context so that no concrete target event can be identified from the displayed text.
   - **Operational meaning of `REJECT`**: `REJECT` denotes strictly that the item is not admitted to event organization based on its currently visible text. It does **not** mean that no event occurred in reality, does **not** mean the event lacks a knowledge-base entry, and is **not** equivalent to a NIL entity/event mention.

---

## 2. Core Admission Scope

- **No complete 5W1H, knowledge-base, or fact-checking requirement**: A post does not need complete dates, locations, participants, or a Wikipedia/knowledge-base entry to qualify. Annotators do **not** perform fact-checking or verify whether a claimed event actually occurred.
- **Broad inclusion of event types when foregrounded**: Commentary, replies, historical events, minor or local incidents, and concrete personal experiences **can qualify for admission**, provided the concrete real-world event fact itself constitutes one of the post's main pieces of information rather than merely serving as a hook, analogy, or background backdrop.
- **Formal statements, decisions, arrangements, and ongoing actions**: Official announcements, formal decisions already made, concrete arrangements already put in place, and clearly ongoing actions qualify as admissible events even when their downstream effects lie in the future.

---

## 3. Six High-Frequency Disambiguation Rules

| Ambiguous Scenario | Operational Decision Criterion |
|---|---|
| **1. Commentary, emotion, or quotations wrapping concrete event facts** | **Do not reject automatically because of opinion, frustration, or direct quotes.** If, after stripping away evaluative language, the displayed text still clearly states a concrete real-world occurrence, match/incident cause, quantitative change, or public statement (e.g., an official calling for AI regulation, an outage caused by a faulty software update, a concrete post-match quote, or a named security's price move), label **`ADMISSIBLE` (`1`)**. If the text consists solely of abuse, pure advocacy, or stance commentary detached from any concrete event fact, label **`REJECT` (`0`)**. |
| **2. Background mention vs. foregrounded event** | If an event is mentioned only as a metaphor, analogy, emotional setup, or backdrop for general discussion (e.g., *"if this outbreak gets politicized..."* or *"Reading up on WWI was madness"*), label **`REJECT` (`0`)**. If the post focuses on reporting new developments, outcomes, or concrete details of that event, label **`ADMISSIBLE` (`1`)**. |
| **3. Wishes, cheering, pure predictions, and hypotheticals** | Pure cheering (e.g., *"Cmon Washington, stomp USC!"*), abstract wishes, or conditional speculation without an already-made decision or announcement are labeled **`REJECT` (`0`)**. However, reporting a **formal decision already taken, an official announcement, or a concrete confirmed arrangement**—even for a future date—is labeled **`ADMISSIBLE` (`1`)**. |
| **4. Bare URLs and context-dependent replies** | Never click URLs or infer an unstated event from words inside a URL path. Bare-link stubs (e.g., only a URL or *"details: https://..."* without readable event prose) and replies whose target event cannot be identified without an unseen parent post (e.g., *"It really is! I loved it there."*) are labeled **`REJECT` (`0`)**. Conversely, if the displayed text itself states a complete concrete event, label **`ADMISSIBLE` (`1`)** even when attached media or the parent post is absent. |
| **5. Financial, security-movement, commercial, and promotional posts** | **Do not reject solely by financial or commercial genre.** Posts reporting concrete transactions, explicit price/market movements of named securities, or launched/ongoing public exhibitions and commercial events are labeled **`ADMISSIBLE` (`1`)**. Generic product advertising, investment slogans, or broad explainer links with no concrete event occurrence are labeled **`REJECT` (`0`)**. |
| **6. Fictional plots vs. real-world release, creation, or viewing events** | Pure discussion of events occurring strictly inside a fictional narrative (without a real-world action) is labeled **`REJECT` (`0`)**. Posts whose core information reports a concrete real-world release, broadcast, attendance/viewing, or completion of a creative work are evaluated by standard specificity and foregrounding criteria. |

---

## 4. Application Across Core and External Cohorts

- Both the 1,584-item core benchmark (`DEV Fit`, `DEV Cal`, `Eval`, `Temporal`) and the 360-item external evaluation cohorts (`CrisisLexT26`, `RumourEval 2019 Reddit`) were annotated under this identical binary criterion.
- On the external archives, native task labels (CrisisLexT26 informativeness/information type; RumourEval 2019 SDQC stance/veracity) were strictly hidden during human annotation; title-only Reddit source posts were judged strictly from the displayed title text.
- Summary inter-annotator agreement statistics (Cohen's $\kappa$, Gwet's AC1, and raw agreement rates across all double-annotated cohorts) are reported in [`data/agreement.csv`](agreement.csv).
