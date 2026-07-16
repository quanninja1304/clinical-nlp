# E01 Clinical NLP Core

This epic converts the official Round 1 Clinical NLP plan into Harness-sized
stories. It replaces the earlier research-oriented story tree that included
entity-pair relations, knowledge graphs, and causal analytics.

## Scope

Build a self-contained Vietnamese clinical concept normalization pipeline, in
two tiers: a CPU-only reproducible baseline/validation scaffold (1-11), and a
lab-GPU neural upgrade tier (13-17) that replaces the rule-based components
where the evidence supports it, followed by a final production freeze (12)
that only runs once the tier the team ships with is settled.

**Baseline / infrastructure tier:**

1. official schema and output validator
2. official score simulator
3. training/dev data generation
4. ICD-10 and RxNorm terminology ingestion
5. entity extraction and type classification (rule-based baseline)
6. assertion prediction (rule-based baseline)
7. candidate-set linking (alias-matching baseline)
8. batch inference and `output.zip`
9. local model/runtime constraint guard
10. error analysis and threshold tuning (rule-based pipeline)
11. reproducibility package

**Neural upgrade tier (lab GPU only):**

13. neural NER fine-tune, benchmarked against the rule-based baseline (5)
14. self-hosted LLM fallback adapter, non-thinking, for assertion fallback and
    candidate rerank
15. embedding/ANN candidate retrieval index, replacing alias-matching where it
    helps
16. threshold tuning and Pareto configuration selection across the assembled
    components
17. cross-encoder reranking baseline, benchmarked against the LLM rerank path
    in 14 as a mandatory comparison before either is adopted in 7

**Final step:**

12. final submission freeze and production run — executed **last**, after the
    neural upgrade tier is either adopted or explicitly deferred, not
    immediately after item 11 despite its lower number.

## Execution Order Note

The item numbers reflect story creation order, not execution order. Three real
dependencies exist that the numbering alone does not show:

- **3 and 4:** Gold `candidates` labels in US-003 require looking up real
  ICD-10/RxNorm codes, so at least a minimal version of the US-004 terminology
  tables must exist first. In practice, start US-004 before or alongside the
  early part of US-003, and do not assign gold candidate labels until a
  terminology lookup is available.
- **12 vs. 13-17:** US-012 (final submission freeze) numerically comes right
  after US-011, but it must run **after** the neural upgrade tier (US-013
  through US-017) is either completed or explicitly, documentedly deferred.
  Freezing and submitting from the baseline tier alone, without a recorded
  decision that the neural tier was skipped and why, defeats the purpose of
  having a neural tier at all.
- **14 and 17 before 16:** US-016's Pareto configuration selection (A/B/C)
  depends on having real benchmark results from both US-014 (LLM) and US-017
  (cross-encoder), since it chooses between and combines them rather than
  assuming either by default.

## Explicitly Out Of Core

- entity-pair relation extraction
- knowledge graph materialization
- cohort analytics or causal analytics
- OCR/scanned input
- external API fallback
- model choices above 9B parameters (applies to every neural component in the
  pipeline, not only components labeled "LLM" — see US-009 and US-017)

## Implementation Rule

Each story should update validation evidence before being marked implemented.
If a module cannot meet its target metric or schedule safety floor, preserve the
error analysis and adjust scope explicitly rather than hiding the failure. This
includes the neural upgrade tier: if a neural component (US-013/014/015/017)
does not beat its baseline on the official score simulator, the baseline is
kept and that outcome is recorded as evidence, not treated as a failed story.
Likewise, if lab-GPU time does not allow evaluating every Pareto configuration
in US-016, the story must record which configurations were skipped and why,
rather than silently narrowing the comparison.

Thresholds and hyperparameters must be tuned only on internal dev data, never on
the unlabeled official 100-file test set. This rule is checked both manually and
automatically through the test-set leakage guard in US-003 and US-010, re-run
against tuning code again in US-016.