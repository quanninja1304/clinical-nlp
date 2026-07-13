# Clinical NLP Round 1 Reproducibility Package

This repository contains a self-contained Vietnamese clinical concept
normalization pipeline for the Round 1 submission format. It reads
`test/input/*.txt`, predicts entity JSON payloads under `output/`, and packages
them as `output.zip`.

Core scope:

- five official entity types
- assertion labels `isNegated`, `isFamily`, and `isHistorical`
- ICD-10 candidate sets for diagnosis entities
- RxNorm candidate sets for medication entities
- schema/package validation before submission

Non-goals for this package are relation extraction, knowledge graph loading,
OCR, analytics, external inference APIs, and model choices above 9B parameters.

## Setup

Use Python 3.12.3 or Python 3.11+. The current verified environment is Python
3.12.3 with the pinned packages in `requirements.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Conda users can instead create the documented environment:

```powershell
conda env create -f environment.yml
conda activate clinical-nlp
```

## Data And Model Locations

Required local data:

- `data/training/splits/seed.jsonl`
- `data/training/splits/dev.jsonl`
- `data/training/splits/silver.jsonl`
- `data/training/splits/audit.jsonl`
- `data/terminology/minimal/icd10_terms.tsv`
- `data/terminology/minimal/rxnorm_terms.tsv`
- `data/terminology/minimal/aliases.tsv`

The model registry is `configs/runtime_constraints.json`. The current pipeline
is a deterministic rule-based baseline registered as
`rule-based-clinical-nlp-baseline` with `parameter_count` 0 and local path
`clinical_nlp`. No model weights are required for normal inference.

The selected dev-set threshold configuration is
`configs/tuning/selected_thresholds.json`.

## Training Or Weight Loading

There is no learned model training step in this package. Extraction, assertion
prediction, candidate linking, and batch packaging are deterministic local
Python rules plus local terminology tables.

To reproduce threshold selection on the internal dev split:

```powershell
python scripts/verify/error_analysis_report.py
python scripts/verify/check_test_set_leakage.py --scope tuning
```

The leakage guard must pass before threshold changes are accepted. The official
test files must never be annotated or used for threshold tuning.

## Inference

Prepare official-style input files:

```text
test/
`-- input/
    |-- 1.txt
    |-- 2.txt
    `-- ...
```

Run the local pipeline:

```powershell
python scripts/run_batch_inference.py `
  --input-dir test/input `
  --output-dir output `
  --zip-path output.zip `
  --expected-count 100
```

The batch CLI runs the runtime guard by default before inference and package
generation. If one input file fails, the runner writes a valid empty JSON list
for that file and records the exception in `batch_inference_errors.jsonl`.

Expected outputs:

```text
output/
|-- 1.json
|-- 2.json
`-- ...
output.zip
```

## Scoring And Diagnostics

Run the official-score simulator fixture:

```powershell
python scripts/verify/run_official_score_simulator.py --fixture tests/fixtures/scoring
```

Run module diagnostics:

```powershell
python scripts/verify/eval_extraction.py
python scripts/verify/eval_assertions.py
python scripts/verify/eval_candidate_linking.py
python scripts/verify/error_analysis_report.py
```

Run the full test suite:

```powershell
python -m pytest tests
```

## Packaging And Validation

Validate the generated submission package:

```powershell
python scripts/verify/check_submission_package.py output.zip --input-dir test/input
```

Run the runtime constraint guard:

```powershell
python scripts/verify/check_runtime_constraints.py
```

Run the complete reproducibility rehearsal:

```powershell
python scripts/verify/check_reproducibility_package.py
```

That rehearsal checks the package manifest, dependency pins, runtime guard,
schema/package validator dry run, score simulator fixture, and a temp-directory
batch inference package.

## Package Manifest

The review manifest is `configs/reproducibility_manifest.json`. It records
source/data/model locations, selected thresholds, dependency files, expected
commands, known limitations, and hardware assumptions.

## Known Limitations

- The current pipeline is a small deterministic baseline, not a trained neural
  model.
- The internal seed/dev fixture is intentionally minimal and synthetic.
- Terminology coverage is limited to the local fixture tables.
- Assertion and linking rules are conservative and may miss real-world phrasing
  outside the fixture vocabulary.
- No external APIs or network calls are used during normal inference.

## Hardware Assumptions

Normal inference is CPU-only and does not require a GPU. The broader project
target mentions an RTX 3090 24GB for future local model work, but this
reproducibility package does not load model weights and has no GPU dependency.
