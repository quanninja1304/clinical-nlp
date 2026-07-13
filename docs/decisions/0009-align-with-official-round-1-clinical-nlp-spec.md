# 0009 Align With Official Round 1 Clinical NLP Spec

Date: 2026-07-10

## Status

Accepted

## Context

The initial Harness setup followed a broader research plan: clinical concept
normalization plus relation extraction, knowledge graph tables, and downstream
analytics. The official Round 1 task statement narrows the scored problem to
entity text, type, assertions, ICD-10/RxNorm candidates, and submission
packaging.

The official task also adds hard constraints that were not represented strongly
enough in the first Harness tree: no external APIs, self-hosted model components
at most 9B parameters, self-created training data, and a reproducibility review
for top teams.

## Decision

Replace the core story tree with the official submission-oriented tree:

1. official schema and output validator
2. official score simulator
3. training/dev data generation
4. ICD-10 and RxNorm terminology ingestion
5. entity extraction and type classification
6. assertion prediction
7. candidate-set linking
8. batch inference and `output.zip`
9. local model/runtime constraint guard
10. error analysis and threshold tuning
11. reproducibility package

Retire entity-pair relation extraction, knowledge graph materialization, cohort
analytics, causal analytics, OCR, external API fallback, and model choices above
9B parameters from the core MVP.

## Consequences

Positive:

- Harness stories now optimize the exact fields and metrics used by the
  competition.
- Entity linking receives explicit priority because candidate scoring has the
  largest official weight.
- Runtime and reproducibility risks are tracked as first-class stories.
- Future coding agents have fewer stale paths that could consume effort without
  improving the submission.

Tradeoffs:

- The project becomes less impressive as a broad research demo in the short
  term.
- Knowledge graph and causal analytics artifacts must be rebuilt later if they
  become useful for a separate report or presentation.

## Follow-Up

- Keep product docs and story packets aligned with the official task statement.
- If the organizer publishes a schema validator or updated scoring details,
  update US-001, US-002, and this decision if needed.
