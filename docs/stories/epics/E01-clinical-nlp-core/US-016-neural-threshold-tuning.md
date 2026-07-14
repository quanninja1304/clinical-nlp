# US-016 Threshold Tuning And Pareto Configuration Selection (Lab-Only)

Status: planned

## Product Contract

Re-run the threshold-tuning process from US-010 against the real neural
components (US-013 NER, US-015 embedding retrieval, US-014 LLM fallback,
US-017 cross-encoder reranker), and — beyond threshold tuning alone — make and
justify the final architecture configuration decision across the
quality/latency/VRAM/license Pareto frontier these components create.

## Relevant Product Docs

- `docs/product/evaluation.md`
- `docs/product/data-generation.md`
- `docs/product/runtime-and-reproducibility.md`

## Dependencies

- Requires US-002 (official score simulator) to exist and be trusted.
- Requires US-013 (neural NER), US-015 (embedding retrieval), US-014 (LLM
  adapter), and US-017 (cross-encoder reranker) to be complete enough to
  produce real predictions and benchmark results on the dev set.
- Supersedes the tuning pass done in US-010, which was necessarily run against
  the rule-based/fixture pipeline available at the time. US-010's process and
  tooling are reused here, not rebuilt — this story is a re-run against a
  different (neural) pipeline plus a configuration-selection decision, not a
  new tuning methodology.
- Must run on the lab PC (RTX 3090), since it requires running inference with
  the neural components across the dev set repeatedly during threshold sweeps
  and configuration comparisons.

## Acceptance Criteria

### Threshold tuning (carried over from US-010's scope, re-run on real components)

- Tuning uses only internal dev data (per the existing test-set hygiene rule);
  the leakage guard from US-003/US-010 is re-run against this story's tuning
  code as well.
- Reports the official-score breakdown (`text_score`, `assertions_score`,
  `candidates_score`, `final_score`) for: rule-based-only pipeline (US-005/
  US-007/US-006 baseline), neural pipeline before tuning, and neural pipeline
  after tuning — three points of comparison, not just before/after.
- Threshold sweeps cover, at minimum: NER confidence threshold (per type, given
  the earlier decision that conservative per-type thresholds may beat noisy
  recall), candidate-set size and score threshold (separately for ICD-10 and
  RxNorm, per the existing asymmetry finding), and the LLM-fallback confidence
  gating threshold from US-014 (when to fall back from rule/encoder to LLM for
  assertions).
- Type-confusion rate and false-positive-by-type are re-measured after tuning,
  not just the aggregate `final_score` — a tuning pass that improves
  `final_score` while making type-confusion worse should be flagged, since type
  errors are zero-credit and disproportionately costly.
- No tuning decision is based on labels or manual annotation of the official
  100-file test set.

### Pareto configuration selection (new — beyond threshold tuning alone)

- The story evaluates at least the following three candidate end-to-end
  configurations, each built from components already benchmarked in prior
  stories, rather than tuning thresholds in isolation from the architecture
  decision:
  - **Configuration A — lightest:** encoder/rule-based assertion classifier
    (US-006 baseline) with no LLM fallback, plus cross-encoder reranker
    (US-017) for candidates. No LLM runtime required in production at all.
  - **Configuration B — balanced:** encoder/rule-based assertion classifier
    with LLM fallback gated by confidence (US-014, using whichever model size
    US-014's own benchmark selected as sufficient), plus cross-encoder
    reranker (US-017) for candidates.
  - **Configuration C — quality-priority:** LLM-based assertion fallback and
    LLM-based candidate reranking (US-014's quality-ceiling model), used more
    broadly than the minimal fallback rate in Configuration B, adopted only if
    the benchmark evidence from US-014/US-017 shows a large enough quality
    gain to justify the added latency, VRAM, and license overhead.
- For each configuration, the following are reported side by side: official
  `final_score` (and its three components) on the dev set, P50/P95 latency for
  the full 100-file batch, peak VRAM under full-pipeline co-residency, and
  license/reproducibility risk level (informed by US-014's license compliance
  checklist).
- The final configuration selected for production (US-008 batch inference and
  US-012 production freeze) is explicitly justified against this side-by-side
  comparison — for example "Configuration B selected: final_score within X of
  Configuration C, at approximately Y% lower latency and Z GB less peak VRAM" —
  not selected by default or by whichever was implemented most recently.
- If time or lab-GPU budget does not allow fully building and measuring all
  three configurations, the story must still record which configurations were
  actually evaluated, which were skipped, and why — an unspoken narrowing of
  the comparison is not acceptable, but an explicitly scoped-down comparison
  (for example only A and B, with C documented as skipped due to time) is.
- Final selected configuration (all thresholds and the architecture choice
  together) is written to a single versioned config file that US-008 (batch
  inference) and US-012 (production freeze) read from — thresholds and
  component choices must not be hardcoded separately in multiple places.

## Design Notes

Keep the same experiment change-log discipline established in US-010: a worse
sweep result, or a configuration that loses the comparison, is still useful
evidence and should be recorded, not discarded. Because this story runs the
full neural pipeline repeatedly across three candidate configurations, budget
lab GPU time accordingly — evaluate Configuration A first (cheapest to build
and measure, and already substantially covered by US-006/US-017's own
individual benchmarks), then B, then C only if B does not already look
sufficient, rather than building all three from scratch in parallel.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_threshold_config.py` |
| Integration | `python scripts/verify/error_analysis_report.py --pipeline neural` |
| Integration | `python scripts/verify/check_test_set_leakage.py --scope tuning` |
| Integration | `python scripts/verify/compare_pareto_configurations.py` |

## Evidence

Record the three-way rule/neural-pre/neural-post score comparison, threshold
sweep tables, type-confusion and false-positive before/after comparison, the
side-by-side Configuration A/B/C comparison table (score, latency, VRAM,
license risk), the final configuration decision with explicit justification,
the final versioned threshold-and-configuration file, and leakage-guard pass
output.
