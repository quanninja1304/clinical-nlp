# 0008 Canonical Tables Before Knowledge Graph

Date: 2026-07-10

## Status

Accepted

## Context

The 21-day Clinical NLP plan includes a knowledge graph and analytics layer.
Using the graph as the first persistence layer would make early extraction,
evaluation, and error analysis depend on graph schema stability.

## Decision

Use canonical JSON/Parquet-style tables as the product source of truth. Build a
knowledge graph as a materialized view for traversal, visualization, and cohort
query ergonomics.

## Alternatives Considered

1. Make Kuzu or Neo4j the central store from the beginning.
2. Store only raw JSON outputs without a canonical table contract.

## Consequences

Positive:

- Earlier modules can be tested without graph infrastructure.
- Evaluation scripts can read stable tables.
- Graph loader errors do not destroy the core pipeline.
- Agent stories can be verified in smaller slices.

Tradeoffs:

- A graph materialization step must be maintained.
- Some graph queries may duplicate table-derived logic.

## Follow-Up

- Keep `docs/product/pipeline-contract.md` and
  `docs/product/kg-and-analytics.md` aligned as storage details evolve.
