# 0008 Canonical Tables Before Knowledge Graph

Date: 2026-07-10

## Status

Superseded by `0009-align-with-official-round-1-clinical-nlp-spec.md`

## Context

The earlier 21-day Clinical NLP plan included a knowledge graph and analytics
layer. At that time, using canonical JSON/Parquet-style tables before a graph
view reduced implementation risk.

## Decision

This decision is no longer a core architecture rule for Round 1. The official
task output does not include relation, graph, cohort, or causal analytics
fields, so the core pipeline now writes only the required per-file JSON
submission outputs.

## Consequences

- Knowledge graph work is removed from the main story tree.
- Canonical table work can return later as optional analysis support, but it is
  not part of MVP scoring or submission.
- See decision 0009 for the current official-plan alignment.
