# US-003 Terminology Ingestion And Indexing

## Status

planned

## Lane

normal

## Product Contract

Parse ICD-10 and RxNorm terminology into normalized tables and build candidate retrieval indexes for entity linking.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`

## Acceptance Criteria

- ICD-10 terms are available as normalized records.
- RxNorm terms are available as normalized records when source data is present.
- Retrieval returns top-k candidates with code, name, code system, and score.
- Index build can run offline once terminology files are available.

## Design Notes

- Do not require UMLS access for the first local smoke test.
- Allow source-specific adapters so public ICD/RxNorm files and UMLS extracts can coexist.

## Validation

| Layer | Expected proof |
| --- | --- |
| Unit | `python -m pytest tests/test_terminology.py` |
| Integration | `python -m pytest tests/test_entity_linking_retrieval.py` |
| E2E | none |
| Platform | none |

## Harness Delta

None expected.

## Evidence

Pending implementation.
