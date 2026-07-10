# Pipeline Contract

## Canonical Flow

```text
raw clinical text
  -> preprocessing with offset preservation
  -> NER and concept typing
  -> context reasoning
  -> entity linking
  -> relation extraction
  -> canonical tables
  -> optional KG materialized view
  -> optional cohort and causal analytics demo
```

## Entity Types

The first version should support at least:

- `disease`
- `medication`
- `symptom`
- `lab_result`
- `patient_info`

## Context Attributes

Each entity can carry:

- `negation`: `affirmed`, `negated`, `uncertain`, or `unknown`
- `experiencer`: `patient`, `family`, `other`, or `unknown`
- `temporality`: `current`, `history`, `future_or_planned`, or `unknown`

## Linking Rules

- Disease mentions link to ICD-10 when a valid code is available.
- Medication mentions link to RxNorm when a valid code is available.
- Candidate generation must return top-k candidates before reranking.
- Reranking must choose from candidates; it must not create free-form codes.
- Every linked code must preserve provenance back to the original span and note.

## Relation Scope

The MVP relation scope is:

- `drug-treats-disease`
- `drug-treats-symptom`
- `test-supports-disease`
- `symptom-suggests-disease`
- `no_relation`

Additional relation types are bonus work and should not weaken MVP proof.

## Storage Contract

Canonical tables are the product source of truth:

- `documents`
- `entities`
- `linked_concepts`
- `contexts`
- `relations`
- `patients`
- `encounters`

The graph database is a materialized view used for traversal, visualization, and cohort query ergonomics.

## Provenance Contract

Every entity, linked concept, context label, and relation must include enough provenance to trace back to:

- document id
- original text span
- character start and end offsets when available
- model or rule source
- confidence or score when available
