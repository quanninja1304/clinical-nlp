# US-005 Context Reasoning

## Status

planned

## Lane

normal

## Product Contract

Infer negation, experiencer, and temporality attributes for extracted entities.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`

## Acceptance Criteria

- Rule-based negation handles common positive and negative triggers.
- Experiencer labels distinguish patient and family contexts.
- Temporality labels distinguish current and historical mentions.
- LLM fallback, if used, is evaluated separately from rules.

## Design Notes

- Implement rules first because they are transparent and easy to debug.
- Store trigger and scope evidence with the context result when available.

## Validation

| Layer | Expected proof |
| --- | --- |
| Unit | `python -m pytest tests/test_context.py` |
| Integration | `python scripts/verify/eval_context.py` |
| E2E | none |
| Platform | none |

## Harness Delta

None expected.

## Evidence

Pending implementation.
