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
