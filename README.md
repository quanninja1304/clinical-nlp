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

US-014 registers two Apache-2.0 self-hosted LLMs below the 9B limit:
`Qwen/Qwen3-4B-Instruct-2507` (4,022,468,096 parameters) as the small fallback
candidate and `Qwen/Qwen3-8B` (8,190,735,360 parameters) as a quality ceiling.
Their ignored local directories are under `models/us014-self-hosted-llm/`.
The 4B model is natively non-thinking; the 8B adapter explicitly disables
thinking. Neither model, its tokenizer, nor its cache is committed, and normal
inference is local-only with `uses_external_api=false`.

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

Provision the pinned US-014 checkpoints once into their ignored local paths.
Only the 4B model is needed for the fallback and reranking ablations; download
the 8B model only to reproduce the quality-ceiling comparison:

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen3-4B-Instruct-2507', revision='cdbee75f17c01a7cc42f958dc650907174af0554', local_dir='models/us014-self-hosted-llm/qwen3-4b-instruct-2507')"
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218', local_dir='models/us014-self-hosted-llm/qwen3-8b')"
```

These setup commands require network access once. All evaluation and batch
commands load only the local paths. Exact licensing and redistribution
obligations are documented in `models/us014-self-hosted-llm/README.md`.

## Inference

Prepare official-style input files:

```text
test/
`-- input/
    |-- 1.txt
    |-- 2.txt
    `-- ...
```

The default command loads the versioned US-016 production configuration from
`configs/tuning/selected_thresholds.json`. Configuration A selects the shipped
rule/rule/alias path and has no weight dependency. The batch report records the
config ID, version, SHA-256, and any explicit CLI overrides:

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

Assertion prediction likewise remains `rule` by default. US-014 adds explicit
local-only ablation and fallback modes:

```powershell
python scripts/run_batch_inference.py --assertion-method llm --llm-device cuda
python scripts/run_batch_inference.py --assertion-method gated_llm --llm-device cuda
```

`gated_llm` sends all low-confidence eligible entities in one request per
document. Strict JSON and exact entity-ID validation are atomic: malformed,
missing, or extra IDs discard the full document response and preserve the rule
predictions. A missing local checkpoint also falls back to rule in ordinary
batch use. Evaluation commands expose validity and fallback counters and do
not silently attribute fallback quality to the LLM arm.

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
python scripts/verify/eval_assertions.py --method rule
python scripts/verify/eval_assertions.py --method llm
python scripts/verify/eval_assertions.py --method gated_llm
python scripts/verify/eval_llm_adapter_benchmark.py
python scripts/verify/measure_pipeline_coresidency_vram.py
python scripts/verify/eval_candidate_linking.py --method alias
python scripts/verify/eval_candidate_linking.py --method embedding
python scripts/verify/eval_candidate_linking.py --method combined
python scripts/verify/calibrate_embedding_thresholds.py
python scripts/verify/eval_candidate_linking.py --method cross_encoder
python scripts/verify/calibrate_cross_encoder_thresholds.py --device cuda
python scripts/verify/benchmark_cross_encoder.py --device cuda
python scripts/verify/eval_candidate_linking.py --method llm_vs_cross_encoder
python scripts/verify/check_us014.py --device cuda
python scripts/verify/check_us017.py --device cuda
python scripts/verify/error_analysis_report.py
python scripts/verify/error_analysis_report.py --pipeline final
python scripts/verify/compare_pareto_configurations.py
python scripts/verify/build_stress_eval.py
python scripts/verify/check_stress_eval.py
python scripts/verify/check_test_set_leakage.py --scope stress_eval
python scripts/verify/eval_stress_pipeline.py --all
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

The US-014 assertion benchmark used the three eligible entities in the held-out
dev fixture. JSON/schema validity was `1.0` and the batch-ID-integrity failure
rate was `0` for every completed LLM arm:

| Assertion method | Official `assertions_score` | Eligible score | Exact match | Micro F1 | LLM invocation | P50/P95 ms | Peak VRAM bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rule | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0 | n/a | 0 |
| 4B LLM only | 0.944444 | 0.833333 | 0.666667 | 0.800000 | 1.000000 | 371.688 / 3078.374 | 8,114,024,448 |
| rule + gated 4B | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.333333 | 369.584 / 369.584 | 8,103,613,952 |
| 8B LLM only | 0.944444 | 0.833333 | 0.666667 | 0.800000 | 1.000000 | 607.682 / 1172.783 | 16,459,015,168 |
| rule + gated 8B | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.333333 | 580.427 / 580.427 | 16,448,325,120 |

The 4B and 8B models produced identical assertion quality. The 8B ceiling
roughly doubled peak VRAM and took 198.944 seconds to load versus 72.564
seconds for 4B, so it provides no basis for adoption. Rule remains the
production assertion path. Gated 4B remains an opt-in fallback/ablation, and
US-016 owns final confidence-threshold tuning. A seed+dev coverage diagnostic
also kept gated 4B at `1.0` with invocation `1/7`; the fixture remains too
small to claim a general quality improvement.

The US-017 dev-only reranking benchmark used the same combined retrieval pools
for every reranked entity:

| Candidate method | Overall `candidates_score` | ICD-10 | RxNorm |
| --- | ---: | ---: | ---: |
| alias | 1.000000 | 1.000000 | 1.000000 |
| combined pool baseline | 1.000000 | 1.000000 | 1.000000 |
| cross-encoder | 0.833333 | 0.666667 | 0.333333 |
| US-014 4B LLM fixed-pool rerank | 1.000000 | 1.000000 | 1.000000 |

Cross-encoder ICD-10 ranking reached Recall@1/3/5 of
`0.333333/1.0/1.0`, MRR@5 `0.75`, and NDCG@5 `0.815465`; RxNorm reached
`1.0` for every reported ranking metric. Its calibrated candidate sets still
underperformed alias for both ICD-10 and RxNorm. The real US-014 comparison
used one fingerprinted combined-pool snapshot for both rerankers. The 4B LLM
returned strict schema-valid opaque-ID rankings for both called documents and
reached `1.0` candidate score, MRR@5, and NDCG@5, but only tied the much lighter
alias path. In the final repository-level rerun, LLM reranking measured
P50/P95 `1007.086/1285.207` ms and 9,185,282,560 bytes peak VRAM, compared
with cross-encoder `57.990/103.565` ms and 987,727,872 bytes. Alias therefore remains selected
for both types; the cross-encoder and LLM are retained as self-hosted lab
ablations. No post-hoc ensemble was selected on the tiny dev set.

An unlabeled CUDA crash/package audit also processed all 100 files from the
Git-ignored organizer `input.zip`: 100 succeeded, 0 failed, crash rate `0`, and
the temporary package validated. Inputs and outputs stayed under temporary
paths; no official file was labeled or used for training or tuning. This audit
is operational evidence only, not a labeled quality score.

US-018 adds a separate frozen private-like diagnostic set under
`data/stress/private_like/`. Its ten 1,016--1,195 character synthetic notes
contain 70 entities across all official types and the required long-note,
assertion-scope, Unicode/raw-offset, lab, medication, and candidate-linking
cases. The canonical fingerprint is
`1cadd17de8b760626e1073fe8f0a0974aea782c10f35ae6f729ba74394eade31`.
It is evaluation-only: `input.zip` contributed aggregate structure statistics
only, and neither stress nor official data may be used to tune or select a
configuration.

The real RTX 3090 Ti all-arm run found rule extraction best but brittle
(`text_score 0.537548`), with neural `0.183594` and hybrid `0.398056`.
Gold-span pure LLM assertions improved the eligible score from `0.750000` to
`0.857143`, while the gated arm had a strict JSON failure. Alias, embedding,
and combined candidate arms tied at `1.0`; cross-encoder scored `0.240196` and
the invalid-response-penalized LLM arm `0.602941`. The rule/rule/alias
end-to-end baseline scored `0.533887`. These results retain the existing
production defaults and motivate independent US-016 calibration plus new
US-013 long-note/raw-offset data; the frozen stress set is not that data.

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

For the final US-012 freeze, run from a clean committed worktree. The wrapper
validates the exact `input/1.txt` through `input/100.txt` archive, forces the
canonical Configuration A with no overrides, blocks on the runtime guard,
fails on any per-file fallback, and writes deterministic ZIP metadata:

```powershell
python scripts/verify/run_production_submission.py --input-zip input.zip --output-dir output --zip-path output.zip --report-path runs/us012-production-run.json
python scripts/verify/reproduce_from_freeze.py --input-zip input.zip --reference-report runs/us012-production-run.json --report-path runs/us012-reproduction.json
python scripts/verify/check_us012.py --package output.zip --input-zip input.zip
```

The first two commands must report identical archive and canonical-entity
SHA-256 values. `input.zip`, staged inputs, run reports, `output/`, and
`output.zip` remain local artifacts and must not be committed.

## Package Manifest

The review manifest is `configs/reproducibility_manifest.json`. It records
source/data/model locations, selected thresholds, dependency files, expected
commands, known limitations, and hardware assumptions.

The recorded US-012 freeze uses source commit
`3c2d3fa09235fc5dfc9869189bb7ab1468520aed` and Configuration A. It processed
100/100 files without fallback and produced local `output.zip` SHA-256
`d857e4dccfd0196a8e5f19805f17633d5eea6ee076235a2a7d4409d201a34526`.
The clean rerun matched the full ZIP and canonical entity digests. This hash is
not a tracked archive: regenerate it from the ignored organizer `input.zip`
using the final-freeze commands above.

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
- US-014 uses two large ignored local checkpoints for executed evidence. The
  4B LLM did not establish an assertion improvement over the perfect current
  rule fixture; gated LLM and fixed-pool reranking remain lab-only. The 8B
  model is a quality ceiling, never the production default merely because it
  fits below 9B.
- No external APIs or network calls are used during normal inference.
- The frozen US-018 set has only ten synthetic notes. It exposes rule
  brittleness and LLM schema failures but is diagnostic only, cannot estimate
  public-test quality, and cannot be reused for model/threshold/prompt tuning.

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

The US-014 full co-residency probe then loaded and executed US-013 NER, US-015
embedding, US-017 cross-encoder, and the 4B LLM together on the RTX 3090 Ti.
It completed with zero OOMs, a peak `nvidia-smi` reading of 10,102 MiB, and
9,544,828,416 bytes peak Torch allocation. This synthetic one-operation-per-
component probe verifies fit and execution; it is not a 100-document latency
claim.
