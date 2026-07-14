# US-011 Reproducibility Package

Status: implemented

## Product Contract

Prepare the source, data, weights, dependency pins, and README commands needed
for top-15 review.

## Relevant Product Docs

- `docs/product/runtime-and-reproducibility.md`
- `docs/product/data-generation.md`
- `docs/product/pipeline-contract.md`

## Acceptance Criteria

- README covers setup, training or weight loading, inference, scoring, and
  output packaging.
- Dependency versions are pinned or otherwise reproducible.
- Required data and model-weight locations are documented.
- Clean setup rehearsal succeeds without hidden local caches.
- Runtime guard and schema/package validators are included in the rehearsal.
- Known limitations and hardware assumptions are documented.

## Design Notes

Start this early with a skeleton README and requirements file, then fill in
exact commands as stories are implemented.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_reproducibility_docs.py` |
| Integration | `python scripts/verify/check_reproducibility_package.py` |
| Story wrapper | `python scripts/verify/check_us011.py` |

## Evidence

- Redo scope on 2026-07-13: repo text surface was inventoried/read across
  harness/docs/product/decision/story/source/tests/data/config, excluding
  generated/runtime artifacts (`.conda`, `__pycache__`, `harness.db`,
  `scripts/bin/harness-cli.exe`). Public `input.zip` remains audit-only and
  batch/submission packaging-only, not annotation, dev labels, threshold
  tuning, or per-file output tuning.
- Root `README.md` now covers setup, training/weight-loading status, inference,
  scoring, output packaging, runtime guard, package validation, known
  limitations, hardware assumptions, and expected output locations.
- Dependency pins are recorded in `requirements.txt`: pytest `7.4.4`, pluggy
  `1.0.0`, iniconfig `1.1.1`, packaging `24.2`, and colorama `0.4.6`.
  `environment.yml` pins Python `3.12.3`, pip `24.0`, and installs
  `requirements.txt`.
- Package manifest is `configs/reproducibility_manifest.json`. It records
  source paths, training/dev/silver/audit data, terminology resources, selected
  thresholds, commands, known limitations, hardware assumptions, and the
  zero-parameter local rule-based model registry entry.
- Model/weight status: `rule-based-clinical-nlp-baseline`, local path
  `clinical_nlp`, parameter count `0`, `weights_required: false`, normal
  inference network required `false`.
- Clean rehearsal now includes `python scripts/verify/error_analysis_report.py`
  so the reproducibility path verifies selected threshold config alignment
  (`threshold_config_alignment.passed: true`) in addition to runtime, schema,
  scoring, batch, and package checks.
- Clean rehearsal command: `python scripts/verify/check_reproducibility_package.py`.
  The rehearsal ran runtime guard, schema/package validator dry run, official
  score simulator fixture, error-analysis threshold-alignment report,
  temp-directory batch inference, and package validation against the temp
  `output.zip`.
- Rehearsal transcript summary: package static checks passed, manifest missing
  paths `[]`, requirements unpinned `[]`, runtime guard passed with 1 model and
  4 stages, package dry-run validation passed, score fixture command returned
  0, error-analysis command returned 0 with selected-threshold alignment
  included in the report, temp batch returned 0 with 2 succeeded files and
  `package_validated: true`, and temp output package validation passed.
- Remaining manual prerequisites: provide official-style unlabeled
  `test/input/*.txt` files before running the real submission batch; no model
  weights or external API keys are required.
- `python -m pytest tests/test_reproducibility_docs.py`: 5 passed, including
  rehearsal coverage for `error_analysis_report.py`.
- `python scripts/verify/check_reproducibility_package.py`: passed with
  rehearsal commands `check_runtime_constraints.py`,
  `check_submission_package.py --dry-run`,
  `run_official_score_simulator.py --fixture tests/fixtures/scoring`,
  `error_analysis_report.py`, temp batch inference, and temp package
  validation.
- `python scripts/verify/check_us011.py`: unit + integration wrapper passed.
- Strict redo verification also passed: `python scripts/verify/check_us008.py`,
  `python scripts/verify/check_us009.py`, `python scripts/verify/check_us010.py`,
  `python scripts/verify/check_training_data.py`,
  `python scripts/verify/check_test_set_leakage.py`,
  `python scripts/verify/check_test_set_leakage.py --scope tuning`, and
  `python scripts/verify/run_official_score_simulator.py --fixture tests/fixtures/scoring`.
- `python -m pytest tests`: 113 passed.
- `git diff --check`: exit 0; only LF/CRLF warnings were printed.
