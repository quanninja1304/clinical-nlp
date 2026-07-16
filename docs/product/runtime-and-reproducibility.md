# Runtime And Reproducibility Contract

## Runtime Constraints

The reproducible solution must be self-contained:

- no OpenAI, Anthropic, Google, or other external inference APIs
- no network calls during normal inference
- any LLM or agent component must be self-hosted
- maximum model size is 9B parameters
- local RTX 3090 24GB is the target development GPU

These constraints apply to the project pipeline, including data-generation
steps that depend on LLMs. If a one-off manual reference step is used, it must
be recorded as provenance and excluded from the required reproducible path.

US-013 registers both the zero-parameter rule fallback/ablation baseline and a
multilingual DistilBERT token classifier below the 9B ceiling. A one-time public
base-weight download is permitted during setup/training, but saved checkpoint
inference must use the local artifact directory with network fallback disabled
and `uses_external_api=false`.

Recorded US-013 hardware evidence is a 24-epoch fp16 run on an NVIDIA GeForce
RTX 3090 Ti. The resulting token classifier has 134,742,539 parameters and
training loss `0.5419759841`. An independent offline rerun with
`--local-files-only` reproduced the exact model artifact SHA-256
`2ec755b5d07a63201d1a6f9dec032dd0d7f1cd88a5dc3fe4a60adebd19a4aa2d`,
training loss `0.5419759841170162`, and eval loss `0.9628821015357971`.
Strict-neural CUDA batch inference subsequently processed all 100 unlabeled
official inputs with 0 failures and a validated temporary package. The US-013
story records the passing repository-wide, runtime, CUDA-evaluation, benchmark,
and reproducibility verification bundle.

Large weights, optimizer state, model caches, `input.zip`, environments,
Harness databases/CLI binaries, and generated submission files are local
artifacts and must not be committed. Small model metadata and exact reproduction
commands remain tracked.

US-015 uses the Apache-2.0
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` encoder pinned at
revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. A strict-offline local
AutoModel load measured 117,653,760 parameters and 384-dimensional embeddings
on the RTX 3090 Ti. The runtime registry records the measured value rather
than relying on the upstream rounded `0.1B` label.

The public weights may be provisioned once, but index build and query load only
the local `models/us015-multilingual-embedding/model` directory. The builder
creates separate ICD-10 and RxNorm `.npz` artifacts using deterministic exact
cosine flat search; it does not claim a FAISS/HNSW ANN implementation for the
small fixture. Model files, vectors, index archives, caches, and generated
build reports are denied by the model directory's `.gitignore`. Only the small
README and manifests are tracked.

Index schema v2 stores an encoder compatibility fingerprint covering pinned
weights, tokenizer/config/pooling content, and the encoding contract. Query
rejects a mismatched encoder, and linker wiring rejects an index whose source
fingerprint differs from the live terminology rows.

The repeated CUDA build encoded 33 name rows in 2.54 seconds on the NVIDIA
GeForce RTX 3090 Ti (about 76.92 ms/row including model load), with
510,923,264 bytes peak allocated and 522,190,848 bytes peak reserved Torch
VRAM. Both generated archive SHA-256 values were identical across consecutive
builds.

US-017 fine-tunes a one-logit sequence-classification head over the same pinned
Apache-2.0 multilingual MiniLM base. The executable checkpoint has 117,654,145
measured parameters and loads only from
`models/us017-cross-encoder/checkpoint-final`. The optimizer uses 33
seed+silver pairs; dev, audit, and `input.zip` are excluded from gradient
updates. Generated weights/tokenizer/training reports are denied by the model
directory `.gitignore` and are not committed.

The verified RTX 3090 Ti run completed 60 steps in 2.13 seconds with
2,427,352,576 bytes peak allocated Torch VRAM. A co-resident benchmark loaded
US-013 NER, US-015 embedding, and US-017 reranker together. It measured
1,541,491,712 bytes peak allocated, 8.78/9.56 ms P50/P95 latency for an
11-pair batch, deterministic repeated scores, and zero OOM occurrences. Normal
inference requires no API credential or network connection. Alias remains the
active candidate-linking mode because the neural reranker did not improve the
internal dev score.

US-014 registers two Apache-2.0 public Qwen checkpoints for local-only
evaluation. `Qwen/Qwen3-4B-Instruct-2507` is pinned at revision
`cdbee75f17c01a7cc42f958dc650907174af0554` with 4,022,468,096 parameters and
is the small fallback candidate. `Qwen/Qwen3-8B` is pinned at revision
`b968826d9c46dd6066d109eabc6255188de91218` with 8,190,735,360 parameters and
is a quality-ceiling benchmark only. Both remain below the 9B maximum and are
registered with `uses_external_api=false`.

The 4B Instruct-2507 model is natively non-thinking. The switchable 8B model
must be rendered with `enable_thinking=False`; reasoning traces are invalid
adapter output. Both models load from ignored directories below
`models/us014-self-hosted-llm` with `local_files_only=True`. One-time public
weight acquisition is documented in that directory's README, but normal
inference requires no network or Hugging Face credential.

Rule assertions remain active by default. The 4B model is available only as a
strict LLM ablation or confidence-gated document-level fallback, and any
generation/schema/entity-ID failure atomically preserves rule output. LLM
candidate reranking is likewise a fixed-pool benchmark arm; alias remains the
active candidate-linking mode. The co-residency verifier retains and executes
US-013 NER, US-015 embedding, US-017 cross-encoder, and US-014 LLM models on
one CUDA device before reporting Torch and sampled `nvidia-smi` memory.

No base/quantized/adapter weights, tokenizer copies, model caches, or generated
runtime reports are committed. The tracked model README and manifest record
the exact model IDs, revisions, parameter counts, local paths, acquisition
commands, and Apache-2.0 redistribution/notice checklist.

US-018 reuses the registered rule, US-013, US-015, US-017, and US-014 4B
components; it adds no model and changes no production runtime mode. Its
strict-offline all-arm stress benchmark executed on the NVIDIA GeForce RTX
3090 Ti with driver 590.44.01, 24,564 MiB total VRAM, sampled peak use of
10,041 MiB, and zero OOM occurrences. Total wall time was 261.026 seconds; the
4B checkpoint load took 84,444.792 ms. The local artifacts remained ignored,
and the tracked evidence contains only small metrics/provenance metadata.

The benchmark intentionally reports invalid model output. The gated assertion
arm failed strict JSON validation, gold-span LLM reranking had 3 invalid
documents, and end-to-end LLM reranking had 10 invalid documents after hitting
its bounded output contract. Those results are quality/runtime evidence, not
fallback success. No external API, credential, or network access was used.

Both LLM checkpoints were executed on the RTX 3090 Ti. The 4B model loaded in
72,564 ms and its dev assertion arm peaked at 8,114,024,448 allocated bytes;
the 8B ceiling loaded in 198,944 ms and peaked at 16,459,015,168 bytes. They
produced identical pure assertion quality, so the smaller checkpoint is the
only retained LLM fallback candidate and remains lab-only behind confidence
gating.

The selected 4B co-residency run loaded and executed US-013 NER, US-015
embedding, US-017 cross-encoder, and US-014 LLM together. It recorded
9,544,828,416 bytes peak Torch allocation, 10,102 MiB sampled peak process/GPU
use from `nvidia-smi`, and zero OOM on the 24,564 MiB RTX 3090 Ti. This is the
verified full-pipeline configuration; the 8B model is a separately measured
quality ceiling and is not claimed as the co-resident default.

US-016 makes `configs/tuning/selected_thresholds.json` the single versioned
production source. Its strict loader selects Configuration A: rule extraction,
rule assertions, and alias candidate linking. Normal inference for this
selection requires no model weights, GPU, network, external API, or credential.
The pinned local neural and LLM metadata remain in the same config only as
inactive, self-hosted ablation provenance; they do not make those artifacts a
production dependency.

US-008 batch inference reads this canonical file instead of maintaining
separate hardcoded architecture choices and thresholds. US-012 consumes the
same loader/config without overrides and freezes a deterministic 100-file
package from clean source commit `3c2d3fa09235fc5dfc9869189bb7ab1468520aed`.
The config explicitly records internal-dev tuning, forbids official-test use,
and marks frozen stress evidence as diagnostic-only. Rule extraction's
private-like stress `text_score=0.537548` is a recorded production risk and
motivates independent, document-disjoint follow-up data rather than tuning on
the frozen corpus.

## Runtime Constraint Guard

The project must include a guard that exits non-zero when a hard constraint is
violated. Packaging and clean-room rehearsal must block on a passing guard
report.

The guard fails if:

- any registered model lacks name, source, local path, or parameter count
- any registered model exceeds 9B parameters
- any pipeline stage declares external API usage
- inference requires, reads, or uses external API credentials
- normal inference requires network access

The guard scans for at least these external API credential names:

- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY`
- `GOOGLE_API_KEY`
- `GOOGLE_GENAI_API_KEY`
- `GEMINI_API_KEY`
- `AZURE_OPENAI_API_KEY`
- `COHERE_API_KEY`
- `MISTRAL_API_KEY`
- `TOGETHER_API_KEY`
- `GROQ_API_KEY`

An environment variable merely existing on a developer machine is not by itself
a failure. It becomes a failure when the project configuration, code path, or
inference runtime requires or consumes it. Suspicious references should be
reported and either removed or explicitly allowlisted with a reason.

`HF_TOKEN` is handled separately: it may be acceptable for one-time local weight
download if allowed by the competition, but normal inference and submission
packaging must not depend on it.

The guard is not a security scanner. It is a competition-compliance check that
prevents accidental drift from the official constraints.

## Reproducibility Package

If selected for top-15 review, the package should include:

- source code
- training/dev data needed for reproduction
- model weights or clear local-weight acquisition instructions allowed by the
  competition
- dependency lock or pinned requirements
- README commands for setup, training, inference, scoring, and packaging
- expected output locations
- known limitations and hardware assumptions

## Clean-Room Rehearsal

Before submission, run a clean setup rehearsal from the README. The rehearsal
must not rely on hidden caches, undocumented manual steps, or private local file
paths outside the package.

## Final US-012 Freeze

The lab-PC production run processed all 100 unlabeled organizer inputs with
zero failures using rule extraction, rule assertions, alias candidates, and no
active reranker. It loaded no model weights, used no GPU, network, credential,
or external API, and produced a schema-valid local `output.zip` with SHA-256
`d857e4dccfd0196a8e5f19805f17633d5eea6ee076235a2a7d4409d201a34526`.
A second run from the same clean commit reproduced that archive byte-for-byte.
The archive and extracted inputs remain ignored local artifacts; the tracked
US-012 evidence stores only hashes, counts, commands, and validation facts.
