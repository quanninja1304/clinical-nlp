# US-007 Relation Extraction MVP

## Status

planned

## Lane

normal

## Product Contract

Extract scoped relations between entities without weakening earlier module validation.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`

## Acceptance Criteria

- Candidate entity pairs are generated deterministically.
- MVP relation labels match the product contract.
- The relation evaluator reports per-label precision, recall, F1, and confusion matrix.
- Scope is reduced rather than hidden if F1 falls below the acceptance gate.

## Design Notes

- Start with a rule or LLM-classifier baseline if labeled relation data is not available.
- Compare predicted entity inputs with gold entity pair inputs when possible.

## Validation

| Layer | Expected proof |
| --- | --- |
| Unit | `python -m pytest tests/test_relations.py` |
| Integration | `python scripts/verify/eval_relations.py` |
| E2E | none |
| Platform | none |

## Harness Delta

None expected.

## Evidence

Pending implementation.
