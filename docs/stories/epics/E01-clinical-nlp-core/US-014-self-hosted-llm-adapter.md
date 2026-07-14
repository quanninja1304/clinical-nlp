# US-014 Self-Hosted LLM Fallback Adapter (Lab-Only)

Status: planned

## Product Contract

Stand up a single, shared, self-hosted LLM inference adapter (at most 9B
parameters, local-only, non-thinking) that serves as a **true fallback** for
assertion prediction (US-006) when the rule/encoder classifier is not
confident, and optionally as one candidate approach for reranking (US-007) —
to be benchmarked against a cross-encoder alternative (US-017) rather than
assumed as the default reranker.

## Relevant Product Docs

- `docs/product/runtime-and-reproducibility.md`
- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`

## Dependencies

- Requires US-009 (runtime constraint guard) to already have a model-registry
  config schema in place; this adapter's model entry must be registered there
  (`model_name`, `parameter_count`, `source`, `local_path`,
  `uses_external_api=false`).
- Used by US-006 (assertion predictor, fallback path only — see confidence
  gating below) and, pending the US-017 benchmark outcome, possibly by
  US-007/US-015 (candidate-set linker rerank path).
- Must run on the lab PC (RTX 3090). Model-size decisions in this story are
  made jointly with US-013 (NER) and US-015 (embedding retrieval) because all
  three may need to be resident in GPU memory at the same time — see the
  co-residency criterion below.

## Framing: Smallest Model That Clears The Quality Bar, Not The Largest Under 9B

The 9B ceiling in the official rules is a hard maximum, not a target. The
right question for this story is not "which model under 9B performs best on
general benchmarks" but **"which is the smallest self-hosted model that clears
a quality bar for assertion classification and (if applicable) reranking, at
acceptable latency and peak VRAM when running alongside US-013 and US-015 on
the same GPU?"**

Qwen3-8B (or a comparable ~8B instruct model) should be used as a **quality
ceiling / upper baseline** to benchmark against — not adopted by default as the
production choice. A smaller model (for example a 3-4B class model) is
preferred over the 8B ceiling model if it comes within a small, pre-registered
quality margin (for example roughly 0.5-1.0 point difference in assertion F1
and in the reranking metric used) while offering materially better
entities/second, peak VRAM, and batch size headroom.

## Acceptance Criteria

### Output contract (hard requirements, not implementation notes)

- The adapter **must** run in non-thinking / fast mode. If the selected model
  has a switchable extended-reasoning mode, that mode is disabled by default.
  Enabling it for a specific case requires a measured accuracy gain on the dev
  set that is shown to outweigh its latency cost — this is an explicit
  exception process, not a default.
- The adapter **must** emit only schema-valid JSON or a constrained label — no
  reasoning trace, explanation text, or extra commentary may appear in the
  output under any configuration used in the shipped pipeline.
- Output format is compact and structured per call type, for example:
  - Assertion batch call, one request per document covering all its eligible
    entities:
    ```json
    {"0": {"isNegated": true, "isHistorical": false, "isFamily": false},
     "1": {"isNegated": false, "isHistorical": true, "isFamily": true}}
    ```
    where keys are the entity ids passed in the request.
  - Candidate rerank call: a compact selection or ranking over the given
    candidate ids only (for example `{"selected": [1, 3]}` or
    `{"ranking": [2, 1, 4, 3]}`), never a free-form code invented outside the
    provided candidate list.
- **Batch id integrity check:** because batching multiple entities into one
  request risks the model dropping, duplicating, or mis-mapping an id, the
  adapter validates that the output key set is an exact match to the input
  entity id set for every call. Any mismatch (missing id, extra id, malformed
  key) is treated as an invalid response for that document and falls back per
  the confidence-gating design below — this failure mode must be measured, not
  assumed away.

### Batching (system-level requirement, not just an optimization)

- LLM calls are batched **per document**, not per entity: one call handles all
  eligible entities (or all reranking candidates) in a given note, subject to a
  practical prompt-length ceiling. Per-entity individual calls are not the
  shipped design given the overhead of repeated prompt prefix, tokenization,
  and KV cache setup across 100 files with potentially many entities each.

### Confidence gating (LLM as true fallback, not a default path)

- The LLM adapter is only invoked for assertion prediction when the
  rule/encoder classifier's confidence falls below a tuned threshold (US-016
  owns the final threshold value; this story only requires the gating
  mechanism to exist and be measurable).
- **LLM fallback invocation rate** is measured and reported as a diagnostic
  signal (for example, a rate in the rough range of 20-30% of eligible entities
  is a reasonable starting expectation to sanity-check against, not a hard
  acceptance gate at this stage). If the fallback rate approaches 100%, that is
  a signal the confidence-gating design or the underlying rule/encoder
  classifier needs review — flag it, do not silently accept an
  always-fallback pipeline.

### Co-residency and system metrics (tier-one criteria, not afterthoughts)

- Peak VRAM is measured for the **full pipeline running together** (NER
  encoder from US-013, embedding/retrieval resources from US-015, and this
  LLM adapter, at the batch size actually used in production), not for the LLM
  adapter loaded in isolation. A standalone `nvidia-smi` reading after loading
  only the LLM is not sufficient evidence.
- Reported system metrics include, at minimum: P50/P95 latency per batch call,
  documents/minute achievable for the full 100-file set, entities/second,
  average generated token count per call (as a sanity check that non-thinking
  mode is actually in effect), JSON/schema validity rate, LLM fallback
  invocation rate, and any out-of-memory occurrences during testing.

### Model registration and license

- Model config is registered per US-009's schema
  (`model_name/parameter_count/source/local_path`, `uses_external_api=false`),
  and `parameter_count` is verified not to exceed 9B.
- **License compliance checklist** (recorded as evidence, not just asserted):
  redistribution terms for the base model and any adapter/merged weights are
  checked against the competition's top-15 source-code-and-weights submission
  requirement, specifically: whether adapter weights may be distributed,
  whether merged weights may be distributed, whether the organizer can
  independently re-run the model, whether a license notice must accompany the
  weights, whether there are commercial-use or acceptable-use restrictions, and
  whether the base model instead requires the recipient to download weights
  themselves (in which case the README in US-011 must document that
  acquisition step precisely). A permissive license (for example Apache 2.0)
  is preferred; a source-available or custom-terms license is not disqualifying
  by itself but must be explicitly checked and recorded before that model is
  selected.

### Comparative benchmark (scoped to fit the 21-day lab-time budget)

- The benchmark compares a small, deliberately limited set of candidates
  rather than an exhaustive sweep, given shared lab GPU time constraints:
  1. The existing rule/encoder baseline (US-006) — assertion quality floor.
  2. One small LLM (roughly 3-4B class), non-thinking.
  3. Qwen3-8B (or comparable ~8B model), non-thinking, as the quality ceiling.
  A cross-encoder reranking baseline is benchmarked separately in US-017 and
  compared against whichever LLM configuration is tested here for the
  reranking task specifically — this story does not need to re-run that
  comparison.
- Benchmark data is split by document, not by entity, to avoid leakage between
  train/seed and evaluation examples from the same note.
- Assertion metrics reported: micro F1, macro F1, per-label F1 (`isNegated`,
  `isHistorical`, `isFamily` reported separately, since `isFamily` is expected
  to be low-frequency and can be masked by aggregate accuracy), and exact-match
  rate on the full three-flag set per entity.
- The final model selection is justified against the smallest-model-that-
  clears-the-bar framing above, not against which model scored highest in
  isolation.

## Design Notes

Keep this adapter's responsibility narrow: local model serving, strict output
schema/id validation, and batching — not prompt-engineering business logic,
which belongs in US-006/US-007. Prefer vLLM for throughput if batch-processing
time matters; llama.cpp is an acceptable fallback if vLLM setup is not feasible
in the lab environment. Do the smaller-model and rule-baseline comparisons
first (cheap, fast) before spending lab time on the 8B ceiling benchmark, so
that if a smaller model already clears the quality bar, the 8B run becomes a
confirmation step rather than the starting point.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_llm_adapter.py` |
| Unit | `python -m pytest tests/test_batch_id_integrity.py` |
| Integration | `python scripts/verify/check_runtime_constraints.py` |
| Integration | `python scripts/verify/eval_llm_adapter_benchmark.py` |
| Integration | `python scripts/verify/measure_pipeline_coresidency_vram.py` |

## Evidence

Record: the three-way benchmark results (rule/encoder baseline, small LLM,
Qwen3-8B-class ceiling) with per-label assertion metrics; batch id-integrity
failure rate observed; LLM fallback invocation rate; full-pipeline peak VRAM
measurement (not standalone); P50/P95 latency and documents/minute for the
100-file scale; average generated token count confirming non-thinking mode is
in effect; the license compliance checklist outcome; and the final model
selection with explicit justification against the smallest-sufficient-model
framing.
