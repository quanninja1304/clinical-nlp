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

US-015 additionally registers the 117,653,760-parameter Apache-2.0
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` embedding model
at pinned revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. Its local
weights live under `models/us015-multilingual-embedding/model`; generated
ICD-10 and RxNorm indexes are separate ignored files under `indexes/`. Neither
weights, tokenizer cache, vectors, nor index archives are committed.

US-017 registers a 117,654,145-parameter sequence-pair classifier fine-tuned
from that same pinned Apache-2.0 multilingual MiniLM base. Its generated local
checkpoint lives at `models/us017-cross-encoder/checkpoint-final/`; weights,
tokenizer copies, training reports, and caches are ignored. Normal scoring is
strictly local (`local_files_only=True`, `uses_external_api=false`). Alias
remains the shipped candidate-linking default.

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

Provision the public embedding checkpoint once into the ignored local model
directory, then build both terminology-specific indexes fully offline:

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42', local_dir='models/us015-multilingual-embedding/model', allow_patterns=['config.json','config_sentence_transformers.json','model.safetensors','modules.json','sentence_bert_config.json','sentencepiece.bpe.model','special_tokens_map.json','tokenizer.json','tokenizer_config.json','unigram.json','1_Pooling/config.json','README.md'])"
python scripts/build_embedding_indexes.py --device cuda
```

The builder uses the tracked terminology TSVs only, forces local/offline model
loading, and emits term counts, fingerprints, checksums, latency, and peak VRAM.

Validate the deterministic pair reformatting, then fine-tune US-017 on the lab
GPU:

```powershell
python scripts/train_cross_encoder.py --validate-only --device cuda
python scripts/train_cross_encoder.py --device cuda
```

The optimizer sees only `seed+silver`: 33 fixed-pool pairs (7 positive, 26
hard negative). Dev contributes 11 evaluation pairs (4 positive, 7 negative)
and is not used for gradient updates. Candidate text uses terminology-backed
preferred names/synonyms/aliases. Because the fixture has no clinical
description column, its required short-description slot is a deterministic
identifier summary built only from the preferred name, terminology, and code;
no unsupported clinical definition is invented.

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

Candidate retrieval remains `alias` by default. With local US-015 artifacts,
the two ablation modes are available end to end:

```powershell
python scripts/run_batch_inference.py --candidate-method embedding
python scripts/run_batch_inference.py --candidate-method combined
python scripts/run_batch_inference.py --candidate-method cross_encoder --cross-encoder-device cuda
```

If an embedding model, index, or device is unavailable, batch inference keeps
the alias linker and reports the fallback reason. Strict evaluation commands
do not permit that fallback silently.

The optional `cross_encoder` mode reranks one combined US-015 pool and cannot
add codes outside it. If the local index/checkpoint/device is missing, ordinary
batch inference atomically falls back to the unchanged alias linker and
reports the reason. Strict cross-encoder evaluation fails instead of silently
substituting alias.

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
python scripts/verify/eval_candidate_linking.py --method alias
python scripts/verify/eval_candidate_linking.py --method embedding
python scripts/verify/eval_candidate_linking.py --method combined
python scripts/verify/calibrate_embedding_thresholds.py
python scripts/verify/eval_candidate_linking.py --method cross_encoder
python scripts/verify/calibrate_cross_encoder_thresholds.py --device cuda
python scripts/verify/benchmark_cross_encoder.py --device cuda
python scripts/verify/eval_candidate_linking.py --method llm_vs_cross_encoder
python scripts/verify/check_us017.py --device cuda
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

The US-015 same-record candidate ablation also keeps alias retrieval as the
selected path for both linkable types:

| Candidate method | Overall `candidates_score` | ICD-10 | RxNorm |
| --- | ---: | ---: | ---: |
| alias | 1.000000 | 1.000000 | 1.000000 |
| embedding | 1.000000 | 1.000000 | 1.000000 |
| alias + embedding | 1.000000 | 1.000000 | 1.000000 |

All arms retrieved every gold code in their top-k pools. A dev-only threshold
sweep selected `0.7` for ICD-10 embedding selection, while `0.8` remained
selected for RxNorm. The calibrated embedding and combined arms then tied, but
did not improve, alias for either terminology. Alias therefore remains the
simpler production default while the self-hosted arms stay available for
ablation and future broader terminology data.

The US-017 dev-only reranking benchmark used the same combined retrieval pools
for every reranked entity:

| Candidate method | Overall `candidates_score` | ICD-10 | RxNorm |
| --- | ---: | ---: | ---: |
| alias | 1.000000 | 1.000000 | 1.000000 |
| combined pool baseline | 1.000000 | 1.000000 | 1.000000 |
| cross-encoder | 0.833333 | 0.666667 | 0.333333 |

Cross-encoder ICD-10 ranking reached Recall@1/3/5 of
`0.333333/1.0/1.0`, MRR@5 `0.75`, and NDCG@5 `0.815465`; RxNorm reached
`1.0` for every reported ranking metric. Its calibrated candidate sets still
underperformed alias for both ICD-10 and RxNorm. Alias remains selected for
both types; cross-encoder is retained as a self-hosted lab ablation. US-014 is
still planned, so `llm_vs_cross_encoder` returns a controlled dependency
blocker with null LLM/ensemble metrics rather than substituting another model.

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
- The US-015 embedding/combined arms reached full retrieval-pool recall but did
  not improve current internal-dev `candidates_score`; alias remains selected
  for both ICD-10 and RxNorm until broader licensed terminology/dev data exists.
- The US-017 cross-encoder is trained and executable but uses only 33 tiny
  synthetic training pairs. It underperformed alias for ICD-10 and did not
  improve RxNorm, so it remains lab-only. Its threshold and reported quality
  both use dev because no separate reranker validation/test split exists.
- US-014 has no runnable LLM reranker, so the mandatory LLM comparison is
  explicitly blocked and no LLM/ensemble metrics are claimed.
- No external APIs or network calls are used during normal inference.

## Hardware Assumptions

Neural training and verification target an RTX 3090-class GPU with 24 GB VRAM.
US-013 was exercised on an NVIDIA GeForce RTX 3090 Ti (24,564 MiB) with a CUDA
12.8 PyTorch build. Rule inference remains CPU-capable; neural/hybrid inference
can run on CUDA or CPU but CUDA is the verified path.

US-015 index building was also verified on the RTX 3090 Ti. The repeated CUDA
build encoded 33 terminology-name rows in 2.538 seconds (76.92 ms per row,
including model load), with 510,923,264 bytes peak allocated and 522,190,848
bytes peak reserved Torch VRAM. The selected alias path and optional embedding
index queries remain CPU-capable after the generated indexes exist locally.

US-017 fine-tuning ran 60 steps in 2.13 seconds on the same RTX 3090 Ti, with
2,427,352,576 bytes peak allocated and 3,024,093,184 bytes peak reserved Torch
VRAM. A co-resident benchmark loaded US-013 NER, US-015 embedding, and US-017
cross-encoder together: an 11-pair batch measured P50/P95 latency of
8.78/9.56 ms, 1,229 pairs/second, 1,541,491,712 bytes peak allocated, and no
OOM. These are internal-fixture system measurements, not official quality or
100-document throughput scores.
