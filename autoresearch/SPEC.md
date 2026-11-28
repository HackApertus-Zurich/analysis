# Triage autoresearch: why Suva picks a judgement

## Goal

Find out which properties of a Federal Supreme Court judgement separate the ones Suva lawyers
picked from the ones they did not, and turn the evidence into better triage features.

Deliverables:

1. `autoresearch/selection-profile.md`: ranked selection criteria, each with evidence, counterexamples
   and a confidence statement.
2. A frozen feature set and score that replaces the a priori `CRITERIA` weights and
   `rule_score_row` in the relevance module.
3. The experiment ledger, so every kept or rejected hypothesis is traceable.

Non-goals: summarization, the UI, Italian judgements, changes to the gate's recall.

## Data facts

Scope is the gated pool in the labeled window (decision dates 2025-07-01 to 2026-03-31),
German and French only. The gate keeps every known positive, so all work happens inside it.

| Slice | Gated rows | Positives | Pick rate |
|---|---|---|---|
| All (DE+FR) | 469 | 80 | 17% |
| DE | 328 | 49 | 15% |
| FR | 141 | 31 | 22% |
| Area evidence: accident | 151 | 58 | 38% |
| Area evidence: disability | 272 | 21 | 8% |
| Other gate reasons | 46 | 1 | 2% |
| Suva named in first 2,500 chars | 132 | 39 | 30% |
| Outcome inadmissible (all languages) | 78 | 1 | 1% |
| Outcome approved or partial (all languages) | 107 | 31 | 29% |
| Decided 2025 Q3 | 145 | 22 | 15% |
| Decided 2025 Q4 | 145 | 28 | 19% |
| Decided 2026 Q1 | 179 | 30 | 17% |

Median text length: 17,448 chars for positives, 12,782 for the rest.
`marked_for_publication` is null on every gated row. `legal_area` is filled on 39% of
target-window rows, so it is not a feature input (the gate's title fallback stays).

## Framing

The labels are positive and unlabeled. Positives are the judgements Suva supplied as
summarization examples. They are relevant, but they are not the full set of relevant
judgements, and they may have been chosen for variety of style or language. Unlabeled rows mix
true negatives with relevant judgements that were never summarized.

Consequences:

- A feature enriched in positives means "Suva relevance or example curation". The selection
  profile states this for every criterion and flags criteria that look like curation (language
  balance, length, topic variety).
- Precision is not measurable. Metrics rank positives against unlabeled rows, and their ceiling
  is below 1.
- No negative labels from Suva exist and none will be requested.

## Roles

| Role | Who | Does |
|---|---|---|
| Researcher | Claude (Claude Code session) | Reads contrast pairs, writes hypotheses, operationalizes them, spot-checks extractions, decides keep or drop, writes the profile |
| Extractor | Apertus v1.5 via the Keera gateway | Answers one feature question per judgement inside an experiment |
| Harness | Python, deterministic | Splits, caching, metrics, acceptance tests, ledger |

Claude never produces a feature value that enters a metric. Every model-derived feature value
comes from Apertus or from deterministic code.

## Splits

Temporal, by `decision_date`:

- Train: 2025 Q3 and Q4, 290 rows, 50 positives. All keep or drop decisions use
  5-fold stratified cross-validation inside train, repeated 5 times with fixed seeds.
- Test: 2026 Q1, 179 rows, 30 positives. Touched once, after the feature set is frozen, for the
  final candidate and every baseline in the same run.
- Target: the 2026 Q2 publication window (no labels), scored with the frozen model for the
  deliverable ranking.

Temporal split mirrors deployment, where the model scores judgements newer than its labels.

## Metrics

Primary, budget-free because the review budget is unknown:

- **PU-AUC**: ROC AUC of the score, positives against unlabeled, on the gated pool.

Secondary, reported but not used for decisions:

- **Recall@k%**: share of positives in the top k% of each quarter's gated pool, k in
  {20, 30, 50}.
- **PU average precision**: a lower bound on true average precision.

Baselines, computed by the same harness on the same splits:

- B0: current `rule_score`.
- B1: current `llm_score`, if cached for the labeled window; otherwise computed once.
- B2: area evidence plus outcome only (the two strongest known signals), as the floor any
  feature set must beat.

## Feature contract

Each feature lives in `autoresearch/features.yaml`:

```yaml
- id: F007
  hypothesis: H007            # link to autoresearch/hypotheses/H007.md
  kind: llm                   # field | regex | llm
  inputs: [full_text]         # allowed: title, full_text, outcome, chamber,
                              # cited_decisions, appealed_court_raw, text_length, language
  question: >-
    Does the Federal Court decide a legal question that it describes as not yet settled, or
    change or clarify earlier case law? Answer yes or no.
  answer: bool                # bool | enum[...] | int
  model: apertus-v1-5-70b
  status: candidate           # candidate | kept | dropped
```

Rules the harness enforces:

- Inputs are limited to the allowed fields. Docket numbers, dates, `legal_area`, summary texts
  and the spreadsheet are never inputs.
- An input field must be non-null on at least 85% of target-window gated rows.
- LLM answers are cached by (feature definition hash, docket, model). Changing a question
  creates a new feature id.
- One Apertus call per row per feature, or one call per row for a batch of codebook fields.

## Score model

L2-regularized logistic regression on kept features, fitted on train folds, regularization
fixed at C = 1.0. At most 8 kept features, so 50 positives support the fit. Coefficients are
reported with their bootstrap intervals in the selection profile.

## Loop

### Seeding (once)

1. **Structured contrast.** Harness tables of pick rate by every allowed field and bucket, on
   train.
2. **Codebook run.** One Apertus call per gated row (469 calls) returning:
   - `suva_role`: appellant | respondent | not a party
   - `branch`: UVG | IVG | MVG | BVG | other
   - `issue`: natural causation | adequate causation | income comparison (LSE/TA1) |
     integrity compensation | daily allowance | relapse or late effect | pension revision |
     benefit reduction | recourse | procedure | other
   - `holding_type`: new principle | clarification | settled law applied | fact appraisal |
     procedural only
   - `suva_won`: yes | no | not applicable
   - `remand`: yes | no

   Each field is a candidate feature and goes through the acceptance test below.
3. **Seed hypotheses.** Claude reads 10 contrast pairs and the HTML summaries of the positives
   in them, then writes the first hypotheses. Summaries may inspire hypotheses but are never
   feature inputs.

Contrast pair: a train positive and its nearest unlabeled train row with the same area
evidence, outcome and language, nearest by TF-IDF cosine on `full_text`.

### Iteration

1. Claude picks the next hypothesis from the queue, or writes a new one from fresh contrast
   pairs, preferring pairs the current model ranks wrong.
2. Claude writes `autoresearch/hypotheses/H###.md`: claim, mechanism (why Suva would care),
   predicted direction, and curation-bias risk. Written before any measurement.
3. Claude operationalizes it as one feature in `features.yaml`.
4. Harness runs extraction on train only.
5. **Extraction check.** Claude reads 10 judgements (5 positives, 5 unlabeled) and compares the
   Apertus answer with the text. Below 8 of 10 correct, the question is reworded (new feature id)
   or the hypothesis is dropped as not measurable.
6. **Acceptance test**, all must pass:
   - Coverage: the feature fires on at least 5 train positives and at most 95% of train rows.
   - Enrichment: odds ratio on train, 95% bootstrap interval excludes 1.
   - Redundancy: absolute correlation below 0.7 with every kept feature.
   - Gain: paired bootstrap of cross-validated PU-AUC, kept set plus feature against kept set,
     gain greater than 0 in at least 90% of 1,000 resamples.
7. Harness appends one row to `autoresearch/ledger.tsv`: iteration, hypothesis, feature,
   extraction agreement, odds ratio and interval, PU-AUC before and after, decision, Apertus
   calls used.
8. A kept feature is committed with the ledger row. A rejected one is committed as a ledger row
   only.

Stop conditions: 8 kept features, 25 iterations, 5 consecutive rejections, or the time box.

### Finalization

1. Freeze `features.yaml` and the model.
2. Run extraction on test and target rows for kept features only.
3. One test evaluation of the frozen model and baselines B0 to B2. Report all, including a loss
   to a baseline.
4. Write `autoresearch/selection-profile.md`: criteria ranked by coefficient, each with odds ratio, two
   example positives, one counterexample, and a relevance or curation verdict.
5. Wire the frozen score into the relevance module as the triage score and regenerate the
   2026 Q2 ranking.

## Layout

```
autoresearch/
  SPEC.md             # this document
  harness.py          # immutable after S1: splits, metrics, acceptance test, ledger
  extract.py          # Apertus calls, reuses LLMClient (cache, retry, concurrency)
  pairs.py            # contrast pair builder
  features.yaml       # the only file the loop edits
  tests/
  hypotheses/H###.md
  ledger.tsv
  results/            # baseline and test evaluation outputs
  selection-profile.md
```

All work for this effort lives in `autoresearch/`. The only change outside it is the final
wiring step into the relevance module.

`harness.py` changes only through a separate, reviewed commit that reruns every kept feature.

## Budget and schedule

27 hours to the deadline.

| Step | What | Time box |
|---|---|---|
| S1 | Harness, splits, metrics, baselines B0 to B2, tests | 3 h |
| S2 | Structured contrast and codebook run | 3 h |
| S3 | Hypothesis loop | 8 h |
| S4 | Freeze, test evaluation, profile, wiring | 3 h |
| Buffer | Gateway outages, reruns | 4 h |

Apertus budget: about 470 calls per row-level feature on the full pool, about 290 on train.
A full loop of 25 iterations is about 7,500 train calls plus the codebook and finalization,
under 12,000 calls. The harness logs gateway rate-limit headers and pauses the loop on
sustained 429s.

## Risks

| Id | Risk | Control |
|---|---|---|
| R1 | Curation bias: positives reflect example choice | Per-criterion verdict in the profile, language and length flagged |
| R2 | Leakage from summaries or labels | Input allowlist enforced by the harness |
| R3 | Overfitting 50 train positives | Feature cap, pre-registered hypotheses, single test touch |
| R4 | Apertus extraction is unreliable | Per-feature 10-item check, deterministic features preferred |
| R5 | Gateway throughput | Caching, train-only extraction during the loop, buffer |
| R6 | Repository layout is being restructured on main | Module imported by name, paths resolved at merge |
