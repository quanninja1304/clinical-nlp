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
