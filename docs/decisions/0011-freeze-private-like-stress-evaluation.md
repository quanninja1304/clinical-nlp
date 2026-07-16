# 0011 Freeze Private-Like Stress Evaluation

Date: 2026-07-16

## Status

Accepted

## Context

The committed seed/dev fixtures are deliberately small and synthetic. Their
near-perfect rule and alias scores cannot show whether those baselines remain
reliable on longer notes with section structure, assertion scope, Unicode raw
offsets, adjacent lab name/results, and harder candidate-ranking contexts.

The organizer archive `input.zip` is the unlabeled official public input. It
may inform aggregate structure statistics and crash/format checks, but using
its individual text, pipeline predictions, pseudo-labels, or hand annotations
for tuning would compromise the evaluation boundary.

## Decision

- `data/stress/private_like/` is a versioned, deterministic, evaluation-only
  dataset. Its raw notes, gold arrays, manifest, distribution, and canonical
  fingerprint are frozen before the first quality run.
- The corpus uses independently authored synthetic notes, local terminology,
  and aggregate public-input structure statistics only. No official note,
  label, or pipeline output may enter it.
- Stress results may diagnose brittleness and create follow-up work, but may
  not select a model, tune a threshold/prompt, change a label, or alter the
  frozen corpus. Any proposed configuration change requires new independent,
  document-disjoint validation data.
- Started model arms that fail generation, schema, identifier, pool, or
  runtime validation remain failures. They are not replaced with baseline
  quality. Missing optional artifacts are controlled skips with null metrics.
- The production defaults remain rule extraction, rule assertions, and alias
  linking. The stress result does not supersede the dev-based decisions in
  ADR 0010.

## Alternatives Considered

1. Label or pseudo-label selected `input.zip` notes. Rejected because it would
   turn official public input into a tuning surface.
2. Generate the corpus on every run and accept a new fingerprint. Rejected
   because model-aware regeneration would make comparisons non-reproducible.
3. Promote the best stress arm immediately. Rejected because the ten-note set
   is diagnostic and frozen, not an independent model-selection split.
4. Hide invalid neural/LLM output behind production fallback. Rejected because
   it would attribute rule or alias quality to the arm being measured.

## Consequences

Positive:

- The repository gains reproducible evidence about long-note and raw-offset
  failures without contaminating the official test boundary.
- Component-isolated and end-to-end comparisons can distinguish extraction,
  assertion, retrieval, reranking, and schema-validity failures.
- Later US-016 calibration work has a diagnostic signal without permission to
  overfit the signal.

Tradeoffs:

- Ten synthetic notes are not an estimate of public-test performance.
- A discovered failure cannot be repaired and re-scored on this same corpus;
  fixes require independent development data and a separately justified
  evaluation.
- Optional local checkpoints remain necessary to reproduce all GPU arms, but
  weights and generated indexes stay outside Git.

## Follow-Up

- US-016 should calibrate assertion confidence on broader document-disjoint
  data and revalidate strict JSON behavior before any LLM promotion.
- Revisit US-013 with independent long-note, lab-result, symptom, and Unicode
  offset training/dev examples; do not train on the frozen stress set.
- Keep alias as the candidate default until a reranker improves it on broader
  independent data with valid output and acceptable latency.
