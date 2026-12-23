# Item-Level Event Admission Annotation Guidelines

## 1. Task Definition

**Item-level event admission** asks whether an individual open-web post warrants admission into downstream event organization (indexing, clustering, event linking, or timeline construction) based **solely on its displayed text and minimal item metadata**.

Each item receives a single binary decision:

- **`1` (Admit)**: The displayed text conveys at least one identifiable real-world occurrence, action, change, outcome, institutional act, or explicit event reference as one of its main pieces of information, and provides sufficient self-contained evidence to serve as an organizing record.
- **`0` (Reject)**: The displayed text does not center on an identifiable real-world event, uses an event only as incidental background or analogy, or lacks sufficient self-contained textual evidence to anchor an organizing record.

---

## 2. Displayed-Evidence Boundary

Annotators must judge each item strictly from its displayed text and minimal item metadata (`published_utc`, `is_reply`, `is_quote`, `has_media` when available).

- **Do not** open external URLs, inspect linked articles, load images or videos, or consult parent posts, quoted posts, or search engines.
- **Do not** verify factual truthfulness, newsworthiness, or knowledge-base (e.g., Wikipedia) coverage. Unverified claims, rumors, or local/personal occurrences can qualify if the post itself states an identifiable real-world event with self-contained evidence.
- **Do not** require complete metadata (exact date, location, named entities, or full participant lists).

---

## 3. Admission Criteria (`1` — Admit)

Admit an item when the displayed text centers on an identifiable real-world event, including:

1. **Concrete real-world occurrences and outcomes**: Disasters, accidents, protests, announcements, legal/institutional acts, scientific releases, policy decisions, sports/public results, or concrete personal/local actions.
2. **Actual statements, decisions, or arrangements**: Reported speech, formal announcements, confirmed plans, or ongoing actions. Do not assume that a proposed future action has already taken place; the statement, decision, or arrangement itself is the event.
3. **Commentary or replies with self-contained event evidence**: An opinionated post or reply qualifies **if** the displayed text itself states an identifiable real-world event rather than merely reacting to an unseen parent post.
4. **Explicit references to concrete events**: Posts whose main content updates, situates, or reports on a specific identifiable real-world event.

---

## 4. Rejection Criteria (`0` — Reject)

Reject an item in any of the following cases:

1. **Non-eventive content**: Abstract opinions, value judgments, general properties, greetings, jokes, promotional slogans, or generic advice/preparedness tips.
2. **Event mentions without organizing focus**: Posts mentioning a real-world event only as a passing example, rhetorical comparison, hashtag, or expression of sympathy/solidarity without reporting concrete event content.
3. **Unresolved context-dependent replies or reactions**: Short replies, questions, or reactions whose event target is missing from the displayed text.
4. **Hypothetical, wishful, or purely fictional content**: Wishes, conditional speculation, or commentary on fictional plots/characters.
5. **Link-only or media-only stubs**: Posts consisting only of a URL, hashtag, emoji, or captionless media reference that cannot establish an event from displayed text alone.

---

## 5. Boundary Clarifications

- **Topical relevance vs. admission**: Topical relevance to an ongoing crisis or news theme is not sufficient for admission; advice, donation appeals, prayers, and general commentary are rejected unless the post itself states a concrete event occurrence or institutional action.
- **Informativeness vs. admission**: Practically useful guidance (e.g., safety tips or emergency numbers) may be informative during a crisis without constituting an event record, whereas a concrete off-topic event post can qualify for admission.
- **Stance and veracity vs. admission**: Expressing agreement, skepticism, or curiosity toward an unseen claim does not qualify unless the comment itself introduces or restates an identifiable event with self-contained evidence.
- **Headline-only submissions**: Forum submissions consisting solely of a title are judged strictly on the title text.

---

## 6. Annotation Workflow and Quality Control

- To facilitate contextual understanding, the annotation interface displayed literal Chinese translations alongside the original English posts. The original English text remained the authoritative basis for annotation. All admission labels and adjudication decisions were made independently by human annotators, without model-generated label suggestions.
- **Core benchmark (`n = 1,584`)**: All items are human-labeled with a planned double-annotated subset (`n = 776`, Cohen's $\kappa = 0.850$, 95% CI `[0.806, 0.890]`, raw agreement `94.3%`) and a supplemental double-annotated audit subset in `DEV Fit` (`n = 97`, $\kappa = 0.754$, raw agreement `90.7%`). All disagreements were resolved through human adjudication.
- **External benchmarks (`n = 360`)**: Both CrisisLexT26 (`n = 180`) and RumourEval 2019 Reddit (`n = 180`) were independently double-annotated under blind presentation (original dataset labels hidden during annotation) with human adjudication of all 19 disagreements (combined $\kappa = 0.877$, 95% CI `[0.820, 0.927]`, Gwet's AC1 = `0.908`). No AI-generated or synthetic examples were used to construct the benchmark or its reference labels.
