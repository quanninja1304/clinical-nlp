# US-009 Local Model And Runtime Constraint Guard

Status: implemented

## Product Contract

Add automated checks that prevent the pipeline from drifting outside official
resource constraints.

## Relevant Product Docs

- `docs/product/runtime-and-reproducibility.md`
- `docs/product/clinical-nlp-overview.md`

## Acceptance Criteria

- Registered model configs include model name, source, local path, and
  parameter count.
- Guard exits non-zero if any model exceeds 9B parameters.
- Guard exits non-zero if a pipeline stage declares external API usage.
- Guard exits non-zero if inference requires, reads, or uses external API
  credentials.
- API credential scan includes at least `OPENAI_API_KEY`,
  `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `GOOGLE_GENAI_API_KEY`,
  `GEMINI_API_KEY`, `AZURE_OPENAI_API_KEY`, `COHERE_API_KEY`,
  `MISTRAL_API_KEY`, `TOGETHER_API_KEY`, and `GROQ_API_KEY`.
- An API-key environment variable merely existing on a developer machine is
  reported but does not fail unless the project requires or consumes it.
- `HF_TOKEN`, if used for allowed one-time weight download, is not required for
  normal inference or submission packaging.
- Packaging and clean-room rehearsal block on a passing guard report.
- Guard report is part of reproducibility evidence.

## Design Notes

This guard is a compliance check, not a full security scanner. Keep it simple,
deterministic, and easy to run in CI or a clean local environment.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_runtime_constraints.py` |
| Integration | `python scripts/verify/check_runtime_constraints.py` |
| Story wrapper | `python scripts/verify/check_us009.py` |

## Evidence

- Redo scope on 2026-07-13: repo text surface was inventoried/read across
  harness/docs/product/decision/story/source/tests/data/config, excluding
  generated/runtime artifacts (`.conda`, `__pycache__`, `harness.db`,
  `scripts/bin/harness-cli.exe`). Public `input.zip` remains audit-only and
  batch/submission packaging-only, not annotation, dev labels, or threshold
  tuning.
- Approved model registry entry is in `configs/runtime_constraints.json`:
  `rule-based-clinical-nlp-baseline`, source `project-local deterministic
  rules`, local path `clinical_nlp`, parameter count `0`.
- Registered pipeline stages are entity extraction, assertion prediction,
  candidate linking, and batch packaging. All declare `external_api: false`,
  `network_required: false`, implementation path, and no normal inference
  credentials.
- Runtime guard implementation is in `clinical_nlp/runtime/constraints.py`.
  It checks model field completeness, model size <= `9000000000`, external API
  declarations, network declarations/source references, required stage
  compliance fields, normal inference credentials, API credential source
  references, and environment credential presence as warning-only evidence.
- API credential scan covers `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
  `GOOGLE_API_KEY`, `GOOGLE_GENAI_API_KEY`, `GEMINI_API_KEY`,
  `AZURE_OPENAI_API_KEY`, `COHERE_API_KEY`, `MISTRAL_API_KEY`,
  `TOGETHER_API_KEY`, and `GROQ_API_KEY`; `HF_TOKEN` is allowed only for
  one-time download declarations, not normal inference.
- Batch CLI `scripts/run_batch_inference.py` runs the runtime guard by default
  before inference/packaging, with an explicit debug-only
  `--skip-runtime-guard` option.
- Passing guard output from `python scripts/verify/check_runtime_constraints.py`:
  `passed: true`, `models_checked: 1`, `stages_checked: 4`,
  `scanned_files: 16`, `issues: []`, `warnings: []`.
- Intentionally failing fixture cases are covered by
  `tests/test_runtime_constraints.py`: model size above 9B, missing model
  field, missing/untyped stage compliance fields, external API declaration,
  network declaration/reference, normal inference credential requirement, source
  reference to external API credential, and `HF_TOKEN` required for normal
  inference.
- Environment API key presence is covered as warning-only evidence and does not
  fail unless config or source requires/uses the credential.
- `python -m pytest tests/test_runtime_constraints.py`: 11 passed.
- `python scripts/verify/check_runtime_constraints.py`: passed.
- `python scripts/verify/check_us009.py`: unit + integration wrapper passed.
- Strict redo verification also passed: downstream `check_us008.py`,
  `check_us010.py`, `check_us011.py`, training data and leakage guards, and
  `python -m pytest tests` with 111 passed.
