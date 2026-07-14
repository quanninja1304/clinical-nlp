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

The organizer-provided `input.zip` is an unlabeled official input archive with
`input/1.txt` through `input/100.txt`. It is ignored by Git and may be used only
for structure/crash audit and final batch inference. It must not be annotated,
added to seed/silver/dev, or used for hyperparameter or threshold tuning.

The model registry is `configs/runtime_constraints.json`. It preserves the
zero-parameter `rule-based-clinical-nlp-baseline` and registers the self-hosted
`us013-multilingual-distilbert-ner` token classifier. Generated neural weights
live under `models/us013-neural-ner/checkpoint-final`; that directory is local
and ignored except for its small text metadata. Normal neural inference loads
only this local path with model-hub/network fallback disabled.

The selected dev-set threshold configuration is
`configs/tuning/selected_thresholds.json`.

## Training Or Weight Loading

Validate the exact seed+silver inputs and leakage policy, then fine-tune on the
lab GPU:

```powershell
python scripts/train_ner.py --validate-only
python scripts/train_ner.py --device cuda --fp16
```

The default base encoder is `distilbert-base-multilingual-cased`, selected for
its fast tokenizer and raw offset mappings. The first training run may download
that public base checkpoint. The saved fine-tuned checkpoint is self-hosted;
inference requires no credential, network call, or external API. Training uses
only `seed` and `silver`; `dev` is held out for evaluation/model selection.
Model weights, optimizer state, caches, and checkpoints are deliberately not
committed. Reproduce them with the command above.

The latest recorded lab run used 24 epochs on an NVIDIA GeForce RTX 3090 Ti.
The saved multilingual DistilBERT token classifier has 134,742,539 parameters
and reached training loss `0.5419759841`. These are run facts, not a claim that
the full repository verification bundle has completed.

An independent 24-epoch `--local-files-only` rerun reproduced training loss
`0.5419759841170162`, eval loss `0.9628821015357971`, and the exact
`model.safetensors` SHA-256
`2ec755b5d07a63201d1a6f9dec032dd0d7f1cd88a5dc3fe4a60adebd19a4aa2d`.

To reproduce threshold selection on the internal dev split:

```powershell
python scripts/verify/error_analysis_report.py
python scripts/verify/check_test_set_leakage.py --scope tuning
```

The leakage guard must pass before training or threshold changes are accepted.
The official `input.zip` files must never be annotated or used for tuning.

## Inference

Prepare official-style input files:

```text
test/
`-- input/
    |-- 1.txt
    |-- 2.txt
    `-- ...
```

Run the shipped rule path (no weight dependency):

```powershell
python scripts/run_batch_inference.py `
  --input-dir test/input `
  --output-dir output `
  --zip-path output.zip `
  --expected-count 100
```

After local fine-tuning, select the optional strict-neural or hybrid arm:

```powershell
python scripts/run_batch_inference.py --model neural --model-path models/us013-neural-ner/checkpoint-final
python scripts/run_batch_inference.py --model rule_neural_hybrid --model-path models/us013-neural-ner/checkpoint-final
```

`neural` is strict and fails model construction if the local checkpoint cannot
be loaded. `rule_neural_hybrid` gives deterministic rule/lab spans priority,
adds non-overlapping neural spans, and retains an observable rule fallback.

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
python scripts/verify/eval_extraction.py --model rule
python scripts/verify/eval_extraction.py --model neural
python scripts/verify/eval_extraction.py --model rule_neural_hybrid
python scripts/verify/benchmark_ner_ablation.py
python scripts/verify/eval_assertions.py
python scripts/verify/eval_candidate_linking.py
python scripts/verify/error_analysis_report.py
```

The recorded same-dev US-013 ablation produced:

| Extraction mode | `text_score` |
| --- | ---: |
| rule | 1.000000 |
| neural | 0.133333 |
| rule + neural hybrid | 0.818182 |

Rule remains the selected shipped path because it scored highest. The hybrid
substantially recovered strict-neural misses but did not exceed rule on this
small synthetic dev slice; the neural checkpoint remains available for local
ablation rather than being force-adopted.

An unlabeled CUDA crash/package audit also processed all 100 files from the
Git-ignored organizer `input.zip`: 100 succeeded, 0 failed, crash rate `0`, and
the temporary package validated. Inputs and outputs stayed under temporary
paths; no official file was labeled or used for training or tuning. This audit
is operational evidence only, not a labeled quality score.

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

- The batch CLI defaults to the deterministic rule baseline because the
  recorded dev ablation scored rule `1.0`, hybrid `0.818182`, and neural
  `0.133333`; neural and hybrid remain explicit local modes.
- The neural NER is real and locally fine-tuned, but the committed seed/silver
  and dev slices are intentionally small and synthetic; reported scores are
  pipeline evidence, not a robust estimate of competition quality.
- Neural weights are generated locally and intentionally excluded from Git.
- Terminology coverage is limited to the local fixture tables.
- Assertion and linking rules are conservative and may miss real-world phrasing
  outside the fixture vocabulary.
- No external APIs or network calls are used during normal inference.

## Hardware Assumptions

Neural training and verification target an RTX 3090-class GPU with 24 GB VRAM.
US-013 was exercised on an NVIDIA GeForce RTX 3090 Ti (24,564 MiB) with a CUDA
12.8 PyTorch build. Rule inference remains CPU-capable; neural/hybrid inference
can run on CUDA or CPU but CUDA is the verified path.
