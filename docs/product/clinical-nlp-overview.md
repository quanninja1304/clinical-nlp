# Clinical NLP Product Overview

## Product Thesis

Build an end-to-end clinical concept normalization system that converts free-form clinical text into structured, validated records.

The system should support clinical notes, discharge summaries, lab result text, and EHR snippets. It extracts medical mentions, assigns concept types, normalizes diseases to ICD-10, normalizes medications to RxNorm when possible, infers context such as negation and history, extracts scoped relations, and exposes downstream analytics.

## Primary Users

- Researcher or competition participant building the system.
- Reviewer evaluating module quality and end-to-end behavior.
- Future coding agent implementing story-sized slices.

## Core Outcome

Given raw clinical text, the pipeline returns structured entities, linked codes, context attributes, relations, provenance, and evaluation artifacts.

## Non-Goals

- Do not claim clinical decision support or treatment recommendation.
- Do not make causal findings a medical conclusion.
- Do not let LLMs invent ICD-10 or RxNorm codes outside candidate sets.
- Do not make the knowledge graph the only source of truth.

## Operating Constraints

- Development target: local workstation with RTX 3090 24GB.
- Timeline: 21 days at 6-8 hours/day.
- Core modules must remain runnable without enterprise GPU infrastructure.
- Canonical JSON/Parquet tables are the source of truth; graph storage is a materialized view.

## Success Shape

- Module-level metrics are reported.
- End-to-end pipeline can process a batch of notes without crashing.
- Human-readable review artifacts exist for errors, ablations, and limitations.
- Harness stories carry concrete verification commands whenever possible.
