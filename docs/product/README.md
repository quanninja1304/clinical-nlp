# Product Docs

These product contracts are the source of truth for the Clinical NLP harness.
They are aligned to the official Round 1 task and supersede the earlier
research-plan version that included relation extraction, knowledge graphs, and
causal analytics.

## Current Product Contracts

- `clinical-nlp-overview.md` - Product thesis, users, non-goals, hard
  constraints, and the competition-shaped success target.
- `pipeline-contract.md` - Canonical input/output schema, entity types,
  assertions, candidate mapping rules, offset rules, and batch submission
  structure.
- `evaluation.md` - Official score simulator contract, module-level diagnostic
  metrics, and acceptance gates.
- `data-generation.md` - Training/dev data creation rules, provenance, test-set
  hygiene, and seed/silver-label expectations.
- `runtime-and-reproducibility.md` - Local model/runtime constraints, no-API
  guardrails, reproducibility package, and top-15 submission expectations.

## Retired Core Scope

The following items are not core product contracts for Round 1:

- entity-pair relation extraction
- knowledge graph materialization
- cohort analytics or causal analytics
- OCR or scanned-document processing
- external API fallback
- model choices above 9B parameters

They can only appear as clearly labeled bonus work after the submission pipeline
is stable.

## Update Rule

When behavior changes:

1. Update the affected product doc.
2. Update or create the story packet.
3. Update durable proof status with `scripts/bin/harness-cli story add` or
   `scripts/bin/harness-cli story update`.
4. Record a decision if the change affects architecture, scope, risk, scoring,
   or a previously settled product rule.
