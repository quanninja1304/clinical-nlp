# US-008 Canonical Tables And KG Materialized View

## Status

planned

## Lane

normal

## Product Contract

Persist pipeline outputs into canonical tables and materialize a graph view for traversal and visualization.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/kg-and-analytics.md`

## Acceptance Criteria

- Canonical tables can be written and read without graph dependencies.
- Graph loader is idempotent for concept nodes.
- Integrity checks detect orphan edges and duplicate code nodes.
- At least one patient subgraph can be visualized or exported.

## Design Notes

- Canonical tables are the source of truth.
- KG is a derived projection.

## Validation

| Layer | Expected proof |
| --- | --- |
| Unit | `python -m pytest tests/test_canonical_tables.py` |
| Integration | `python scripts/verify/check_kg_integrity.py` |
| E2E | none |
| Platform | none |

## Harness Delta

None expected.

## Evidence

Pending implementation.
