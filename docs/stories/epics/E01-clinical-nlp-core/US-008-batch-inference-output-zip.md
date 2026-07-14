# US-008 Batch Inference And Output Zip

Status: implemented

## Product Contract

Run inference over the official-style input directory and produce a valid
`output.zip` archive.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`
- `docs/product/runtime-and-reproducibility.md`

## Acceptance Criteria

- Reads `test/input/1.txt` through the expected numbered input files.
- Writes matching `output/1.json` files.
- Produces `output.zip` with the expected root folder.
- Validates each JSON before packaging.
- Handles empty, entity-free, very long, and malformed text files without
  crashing the batch.
- Crash rate on the official 100-file test set is 0%.

## Design Notes

If a single file fails, write a valid empty JSON list for that file and record
the exception in logs instead of losing the full batch.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_batch_inference.py` |
| Integration | `python scripts/verify/check_submission_package.py` |
| Story wrapper | `python scripts/verify/check_us008.py` |

## Evidence

- Redo scope on 2026-07-13: repo text surface was inventoried/read across
  harness/docs/product/decision/story/source/tests/data/config, excluding
  generated/runtime artifacts (`.conda`, `__pycache__`, `harness.db`,
  `scripts/bin/harness-cli.exe`). Public `input.zip` remains allowed only for
  unlabeled audit and batch/submission packaging, not annotation, dev labels, or
  threshold tuning.
- Batch runner implemented in `clinical_nlp/batch/inference.py`; CLI entrypoint
  is `python scripts/run_batch_inference.py --input-dir test/input --output-dir
  output --zip-path output.zip`.
- Pipeline composition is local-only: entity extraction -> assertion prediction
  -> candidate-set linking -> per-file schema validation -> `output/*.json` ->
  `output.zip` -> submission package validation.
- Package tree produced by smoke verification:
  `output.zip/output/1.json`, `output.zip/output/2.json`,
  `output.zip/output/3.json`, and `output.zip/output/4.json`.
- Smoke inputs covered entity-bearing, empty, entity-free, and very long text
  files. Runtime summary: 4 files processed, 4 succeeded, 0 failed, crash rate
  `0.0`, package validation `true`.
- Validator output: `Submission package validation passed: <tmp>/output.zip`.
- Single-file failure behavior covered by unit tests: pipeline exception and
  invalid UTF-8 both write a valid `[]` fallback and record JSONL error logs
  outside the archive. The invalid UTF-8 regression now exercises the default
  package-validation path, producing a valid `output.zip` with
  `package_validated: true` instead of failing after fallback output was
  written.
- `python -m pytest tests/test_batch_inference.py`: 6 passed.
- `python -m pytest tests/test_official_schema.py`: 16 passed, confirming the
  submission-package validator remains strict by default outside the batch
  runner's logged-fallback path.
- `python scripts/verify/check_us008.py`: unit + smoke batch + submission
  validator passed.
- Strict redo verification also passed: downstream `check_us009.py`,
  `check_us010.py`, `check_us011.py`, training data and leakage guards, and
  `python -m pytest tests` with 110 passed.
