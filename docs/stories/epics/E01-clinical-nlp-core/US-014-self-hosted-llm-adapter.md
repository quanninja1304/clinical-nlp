# US-014 Self-Hosted LLM Fallback Adapter (Lab-Only)

Status: implemented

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

## Implemented Runtime Contract

The shared adapter and its assertion/reranking consumers are implemented with
strictly local Transformers loading. Following the recorded benchmarks, the
active production paths remain the existing rule assertion predictor and alias
candidate linker:

| Role | Model | Pinned revision | Parameters | Runtime path |
|---|---|---|---:|---|
| Small fallback candidate | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` | 4,022,468,096 | `models/us014-self-hosted-llm/qwen3-4b-instruct-2507` |
| Quality ceiling only | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | 8,190,735,360 | `models/us014-self-hosted-llm/qwen3-8b` |

Both models are Apache-2.0, public, ungated, below 9B, and registered with
`uses_external_api=false`. The 4B Instruct-2507 checkpoint is natively
non-thinking. The 8B chat template is always called with
`enable_thinking=False` and is never selected merely because it fits the
parameter ceiling.

The assertion integration supports `rule`, strict `llm`, and `gated_llm`.
Eligible low-confidence entities are sent in one document-level request. A
response is accepted only if it is one strict JSON object whose entity IDs
exactly equal the requested IDs and whose three flag values are booleans.
Missing artifacts, generation errors, invalid JSON, invalid schema, and ID
mismatches discard the whole document response and preserve the rule result.

The optional reranking integration receives only the fixed combined US-015
pool and exposes opaque entity/candidate IDs to the model. A valid response
must rank every supplied candidate exactly once and cannot introduce a code.
This is a benchmark arm only; alias remains the active candidate-linking mode.

## Artifact And License Policy

Exact acquisition commands, license obligations, and local path conventions
are recorded in `models/us014-self-hosted-llm/README.md` and `manifest.json`.
Network access is permitted only for one-time public weight provisioning.
Normal inference uses the local path with `local_files_only=True` and no API
credential. Base weights, quantized copies, adapters, tokenizer assets,
Hugging Face/vLLM caches, and generated reports are ignored runtime artifacts
and are not committed.

Apache-2.0 permits use, modification, commercial use, and redistribution
subject to its license/notice and modification-marking conditions. Both pinned
repositories are public and ungated, so an organizer can independently
provision the exact revisions without a token. If weights are redistributed
outside this source repository, the applicable license, attribution, NOTICE,
and modification notices must accompany them.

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
| Repository | `./.conda/bin/python -m pytest tests` |
| Runtime | `./.conda/bin/python scripts/verify/check_runtime_constraints.py` |
| Story bundle | `./.conda/bin/python scripts/verify/check_us014.py --device cuda` |
| Assertion benchmark | `./.conda/bin/python scripts/verify/eval_llm_adapter_benchmark.py` |
| Co-residency | `./.conda/bin/python scripts/verify/measure_pipeline_coresidency_vram.py` |
| Rule assertion arm | `./.conda/bin/python scripts/verify/eval_assertions.py --method rule` |
| LLM assertion arm | `./.conda/bin/python scripts/verify/eval_assertions.py --method llm` |
| Gated assertion arm | `./.conda/bin/python scripts/verify/eval_assertions.py --method gated_llm` |
| Reranking comparison | `./.conda/bin/python scripts/verify/eval_candidate_linking.py --method llm_vs_cross_encoder` |
| Leakage | `./.conda/bin/python scripts/verify/check_test_set_leakage.py --scope llm_adapter` |
| Diff hygiene | `git diff --check` |

## Evidence

The complete command ledger, per-label metrics, runtime counters, license
checklist, and artifact exclusions are in
`US-014-self-hosted-llm-adapter-evidence.json`.

Dev assertion results were:

| Arm | `assertions_score` | Eligible score | Exact match | Micro F1 | Invocation | P50/P95 ms | Peak VRAM bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| rule | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 0 / 0 | 0 |
| 4B LLM | 0.944444 | 0.833333 | 0.666667 | 0.800000 | 1.000000 | 371.688 / 3078.374 | 8,114,024,448 |
| 4B gated | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.333333 | 369.584 / 369.584 | 8,103,613,952 |
| 8B LLM | 0.944444 | 0.833333 | 0.666667 | 0.800000 | 1.000000 | 607.682 / 1172.783 | 16,459,015,168 |
| 8B gated | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.333333 | 580.427 / 580.427 | 16,448,325,120 |

Every LLM assertion response was strict JSON/schema valid and the observed
batch-ID-integrity failure rate was zero. The final seed+dev 4B diagnostic
scored `0.961538` in pure mode and `1.0` when gated; gating invoked the model
for 1 of 7 eligible entities (`0.142857`), so this is not an always-LLM design.
The 4B and 8B pure arms had identical quality, while 4B loaded faster and used
approximately half the model VRAM. The 8B ceiling was therefore not adopted.

The fixed-pool reranking comparison used immutable pool fingerprint
`6b8aade50d9733ca61ff771c2234ff52b5dacf8233695924180993b506fc697e`.
The 4B LLM reached `candidates_score=1.0`, versus `0.833333` for the
cross-encoder, with strict opaque-ID/schema validity. It only tied alias `1.0`
while running much slower: the final repository-level rerun measured LLM
P50/P95 `1007.086/1285.207` ms versus `57.990/103.565` ms for the
cross-encoder. Alias remains selected for ICD-10
and RxNorm; no post-hoc ensemble was claimed.

The real RTX 3090 Ti co-residency run loaded and executed US-013 NER, US-015
embedding, US-017 cross-encoder, and the selected 4B LLM together. Peak Torch
allocation was 9,544,828,416 bytes, sampled `nvidia-smi` peak was 10,102 MiB,
and no OOM occurred. `input.zip` and public labels were excluded from every
scored benchmark, threshold, prompt, model, and production-path decision.
