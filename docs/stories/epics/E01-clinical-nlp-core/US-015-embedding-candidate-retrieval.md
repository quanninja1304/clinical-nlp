# US-015 Embedding/ANN Candidate Retrieval Index (Lab-Only)

Status: planned

## Product Contract

Replace the deterministic alias/string-matching candidate linker (US-007
baseline) with an embedding-based retrieval index for ICD-10 and RxNorm
candidate generation, feeding into the same calibrated candidate-set logic
already defined in US-007.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`
- `docs/product/runtime-and-reproducibility.md`

## Dependencies

- Requires US-004 (terminology tables for ICD-10/RxNorm) to be complete.
- Extends, rather than replaces the acceptance criteria of, US-007 — the
  deterministic alias matcher from US-007 remains as a fallback/ablation
  baseline and as a candidate-pool supplement (union of alias-match and
  embedding-retrieval candidates is likely stronger than either alone).
- May use the US-014 LLM adapter for reranking the retrieved candidate pool,
  but retrieval itself should not require the LLM adapter — a smaller
  embedding model is sufficient and cheaper to run over the full terminology
  set.
- Must run on the lab PC (RTX 3090) for index-building; querying the built
  index at inference time is lightweight enough to potentially run on CPU, but
  building/encoding the full ICD-10 + RxNorm term set is not.

## Real Data Findings (carried over from US-004/US-007 audit)

The public data audit found that `THUỐC` mentions are largely English generic
drug names, close to RxNorm's own English naming — retrieval quality there is
expected to be reasonably strong even with simpler matching. `CHẨN_ĐOÁN`
mentions are Vietnamese medical terminology needing a real semantic bridge to
English ICD-10 terms — this is where embedding-based retrieval is expected to
matter most, and where effort should be concentrated.

## Acceptance Criteria

- Two separate embedding indexes are built: one for ICD-10 terms (code,
  preferred name, synonyms, and any Vietnamese bridge terms from US-004), one
  for RxNorm terms — never a single shared index, consistent with the existing
  US-007 rule of separate ICD-10/RxNorm resources.
- The embedding model used is self-hosted, local, and — if it is an LLM-class
  model — subject to the same ≤9B constraint; a dedicated smaller sentence/
  multilingual embedding model (well under 9B) is expected and preferred here
  for retrieval efficiency, registered in the runtime config per US-009.
- Index build is deterministic and reproducible from the terminology tables
  (same input produces the same index), and runs fully offline.
- Retrieval-pool recall (does the correct code appear anywhere in the top-k
  retrieved candidates) is measured and reported **separately for ICD-10 and
  RxNorm**, consistent with the difficulty asymmetry already documented in
  US-004/US-007.
- The retrieved candidate pool feeds into the same calibrated candidate-set
  selection logic from US-007 (threshold tuning, max candidates per entity,
  deterministic output ordering) — this story does not introduce a separate,
  parallel selection mechanism.
- Comparison is made between: alias-matching only (US-007 baseline), embedding
  retrieval only, and the union/combination of both, measured via the official
  score simulator's `candidates_score` component (US-002), not just raw
  retrieval recall.
- If embedding retrieval does not improve `candidates_score` over the
  alias-matching baseline for a given entity type (for example if it turns out
  unnecessary for `THUỐC` given the English-to-English matching finding), this
  is reported explicitly and the simpler baseline may be kept for that type.

## Design Notes

Given the effort-asymmetry finding (disease linking is the harder, higher-value
problem), prioritize getting the ICD-10 embedding index and its evaluation
working first, and treat the RxNorm embedding index as lower priority — it may
turn out the US-007 alias-matching baseline is already sufficient for
medications, in which case effort is better spent elsewhere (US-013, US-016).

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_embedding_retrieval.py` |
| Integration | `python scripts/verify/eval_candidate_linking.py --method embedding` |
| Integration | `python scripts/verify/eval_candidate_linking.py --method combined` |

## Evidence

Record index build logs and term counts, retrieval-pool recall broken down by
ICD-10 vs RxNorm, `candidates_score` comparison across alias-only/
embedding-only/combined configurations, and the final configuration decision
per entity type with justification.
