# US-001 Clinical Schema And Golden Fixtures

## Status

planned

## Lane

normal

## Product Contract

Define stable schemas and small golden fixtures for documents, entities, linked concepts, context labels, relations, and canonical tables.

## Relevant Product Docs

- `docs/product/clinical-nlp-overview.md`
- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`

## Acceptance Criteria

- Canonical schemas exist for pipeline input and output.
- Fixtures cover at least one disease, medication, symptom, lab result, and patient info mention.
- Fixtures include negation, family history, history/current temporality, and at least one relation candidate.
- A validation command checks fixture schema compatibility.

## Design Notes

- Keep schema definitions independent of model implementation.
- Preserve raw text offsets for every fixture entity.
- Prefer JSONL fixtures for early tests.

## Validation

| Layer | Expected proof |
| --- | --- |
| Unit | `python -m pytest tests/test_schema_fixtures.py` |
| Integration | none |
| E2E | none |
| Platform | none |

## Harness Delta

Initial product-specific story for the Clinical NLP harness setup.

## Evidence

Pending implementation.
