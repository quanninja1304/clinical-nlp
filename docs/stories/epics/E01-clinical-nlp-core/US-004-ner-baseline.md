# US-004 NER Baseline And Evaluation

## Status

planned

## Lane

normal

## Product Contract

Implement a baseline NER and concept typing module for the five required entity types, with evaluation reports and error logs.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`

## Acceptance Criteria

- NER output follows the canonical entity schema.
- The module reports F1 by entity type.
- Error analysis separates boundary errors from type errors.
- Low-confidence or failed cases are persisted for regression testing.

## Design Notes

- Start with the simplest reliable baseline.
- LLM fallback is allowed only when its outputs are schema-validated.

## Validation

| Layer | Expected proof |
| --- | --- |
| Unit | `python -m pytest tests/test_ner.py` |
| Integration | `python scripts/verify/eval_ner.py` |
| E2E | none |
| Platform | none |

## Harness Delta

None expected.

## Evidence

Pending implementation.
