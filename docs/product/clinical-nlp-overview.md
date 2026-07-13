# Clinical NLP Product Overview

## Product Thesis

Build a self-contained clinical concept normalization system for Vietnamese
free-form clinical text. The system reads `.txt` notes and produces the exact
JSON files required for the official submission.

The product is submission-first. It should detect medical mentions, assign one
of the five official concept types, attach assertion labels, and map diagnoses
to ICD-10 or medications to RxNorm when applicable.

## Primary Users

- Competition participant building and tuning the system.
- Reviewer checking output format, metrics, and reproducibility.
- Future coding agent implementing one Harness story at a time.

## Core Outcome

Given raw Vietnamese clinical text, the pipeline returns a list of entities:

- original text span
- character offsets using Python-style end-exclusive slicing
- official entity type
- assertion set
- candidate mapping set

For the official batch, the pipeline must generate `output.zip` containing
`output/1.json` through `output/100.json`.

## Hard Constraints

- No external APIs in the reproducible pipeline.
- Any LLM or agent component must be self-hosted and at most 9B parameters.
- The 100 official test `.txt` files are unlabeled and must not be annotated,
  converted into a dev set, or used for threshold/hyperparameter tuning.
- Training data must be created separately with recorded provenance.
- If the team reaches the top-15 review stage, source code, data, model weights,
  and README instructions must be reproducible by the organizer.

## Non-Goals

- Do not implement entity-pair relation extraction in the core pipeline.
- Do not make a knowledge graph a core dependency.
- Do not include cohort, causal, or downstream analytics in the MVP.
- Do not process OCR or scanned inputs.
- Do not let an LLM invent codes outside the candidate resources.
- Do not claim clinical decision support or medical recommendation behavior.

## Success Shape

- Output schema validation passes before any scoring or packaging step.
- Official score simulator reports text, assertions, candidates, and final
  weighted score on the internal dev set.
- Batch inference processes all 100 official `.txt` files without crashing.
- Runtime guard confirms local-only execution and model size compliance.
- README and dependency files can reproduce the pipeline from a clean setup.
