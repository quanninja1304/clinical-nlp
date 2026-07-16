# US-015 Embedding/ANN Candidate Retrieval Index (Lab-Only)

Status: implemented

## Product Contract

Add embedding-based ICD-10 and RxNorm candidate generation without replacing
the deterministic US-007 alias/string matcher as the production default,
fallback, or ablation baseline. Both retrieval arms feed the calibrated
candidate-set logic already defined in US-007.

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
- Does not use an LLM reranker or cross-encoder. Those remain separate US-014
  and US-017 concerns; US-015 exposes only the scored candidate-pool boundary
  they could consume later.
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

The selected encoder is the Apache-2.0
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` revision
`e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. Strict-offline local loading on
the lab RTX 3090 Ti measured 117,653,760 parameters and 384-dimensional
embeddings. US-015 stores weights and the two generated index archives only
under the deny-all `models/us015-multilingual-embedding/` artifact root; no
weight, vector, cache, or index binary is committed.

The fixture implementation uses deterministic `exact_cosine_flat` retrieval,
not an unsupported claim of HNSW/FAISS ANN. Its build/load interface preserves
the option to replace the backend when the licensed terminology tables become
large, while keeping ICD-10 and RxNorm artifacts separate.

Index schema v2 records an encoder compatibility fingerprint over the pinned
weight, tokenizer/config/pooling files, and encoding contract. Query rejects a
mismatched encoder, while linker setup rejects a source fingerprint that no
longer matches the live terminology rows. Expected artifact/device failures
remain observable per terminology and fall back to alias in production; strict
evaluation rejects implicit fallback.

## Verification

| Level | Command |
|---|---|
| Full suite | `python -m pytest tests` |
| Unit | `python -m pytest tests/test_embedding_retrieval.py` |
| Integration | `python scripts/build_embedding_indexes.py --device cuda` |
| Integration | `python scripts/verify/eval_candidate_linking.py --method alias` |
| Integration | `python scripts/verify/eval_candidate_linking.py --method embedding` |
| Integration | `python scripts/verify/eval_candidate_linking.py --method combined` |
| Calibration | `python scripts/verify/calibrate_embedding_thresholds.py` |
| Guard | `python scripts/verify/check_test_set_leakage.py --scope candidate_linking` |
| Runtime guard | `python scripts/verify/check_runtime_constraints.py` |
| Story wrapper | `python scripts/verify/check_us015.py` |

## Evidence

Durable machine-readable evidence is recorded in
`US-015-embedding-candidate-retrieval-evidence.json` beside this story.

- The strict-offline CUDA build ran on an NVIDIA GeForce RTX 3090 Ti and
  encoded 33 name rows. Consecutive builds produced identical schema-v2
  archives: ICD-10 had 5 terms/20 rows (29,280 bytes, SHA-256
  `c4925cefd7d886fca7c47628cf1cecdf00038fd0cbd5ce5edaf2e43f70b5bdd4`);
  RxNorm had 5 terms/13 rows (21,699 bytes, SHA-256
  `50ed698537d84c8c7d05561bcb7d63b78908550efc21bed05f2eb05fc83e6991`).
- Peak Torch VRAM was 510,923,264 bytes allocated and 522,190,848 bytes
  reserved. The recorded standalone build took 2.538 seconds (76.92 ms/row,
  including model load).
- On 6 internal seed/dev documents with 5 linkable entities, alias-only,
  embedding-only, and combined each scored `1.0` overall and separately for
  ICD-10/RxNorm using the official simulator's `candidates_score`. Per-type
  candidate-set Jaccard and retrieval-pool recall were also `1.0` for every
  arm; strict embedding and combined evaluation used no fallback.
- Dev-only calibration selected ICD-10 threshold `0.7`. RxNorm threshold `0.8`
  was retained on an exact tie across all swept thresholds.
- Alias remains the selected production path for both ICD-10 and RxNorm
  because embedding and combined did not improve the simpler baseline.
  Embedding and combined remain available for self-hosted ablation.
- Full verification passed (`173` tests), as did the runtime guard, leakage
  guard, CUDA story wrapper, three exact evaluation commands, and
  `git diff --check`.
- `input.zip` and public-test labels were not used to tune thresholds, select a
  method, or build the indexes. Model weights, generated indexes, caches,
  environments, Harness state/binary, input/output archives, and other binary
  runtime artifacts remain ignored and uncommitted.
