# US-006 Entity Linking Retrieval And Rerank

## Status

planned

## Lane

normal

## Product Contract

Link disease and medication mentions to constrained ICD-10 and RxNorm candidates.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`

## Acceptance Criteria

- Candidate generation returns top-k candidates for supported entity types.
- Accuracy@1 and Accuracy@5 can be measured on gold or reviewed samples.
- Retrieval failures are separated from rerank failures.
- Reranker cannot invent a code outside the candidate list.

## Design Notes

- Use fuzzy and embedding retrieval together when useful.
- Keep disease and medication indexes separate unless evidence shows a shared index is better.

## Validation

| Layer | Expected proof |
| --- | --- |
| Unit | `python -m pytest tests/test_entity_linking.py` |
| Integration | `python scripts/verify/eval_linking.py` |
| E2E | none |
| Platform | none |

## Harness Delta

None expected.

## Evidence

Pending implementation.
