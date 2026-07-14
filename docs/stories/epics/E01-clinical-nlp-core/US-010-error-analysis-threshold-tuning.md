# US-010 Error Analysis And Threshold Tuning

Status: implemented

## Product Contract

Use the official score simulator and module diagnostics to tune thresholds on
the internal dev set.

## Relevant Product Docs

- `docs/product/evaluation.md`
- `docs/product/data-generation.md`

## Acceptance Criteria

- Tuning uses only internal dev data.
- Reports official-score breakdown before and after tuning.
- Separates extraction/type, assertions, and candidate-linking error buckets.
- Candidate-set size, ICD/RxNorm thresholds, and type thresholds are documented.
- No tuning decision is based on labels or manual annotation of official test
  files.
- Test-set leakage guard is re-run against tuning code and configs before
  finalizing thresholds.
- Leakage-guard failures block threshold finalization until fixed or explicitly
  allowlisted as an unlabeled audit/batch-inference use.

## Design Notes

Keep a change log of threshold experiments. A worse experiment is still useful
evidence if it explains which direction not to pursue.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_error_analysis.py` |
| Integration | `python scripts/verify/error_analysis_report.py` |
| Integration | `python scripts/verify/check_test_set_leakage.py --scope tuning` |
| Story wrapper | `python scripts/verify/check_us010.py` |

## Evidence

- Redo scope on 2026-07-13: repo text surface was inventoried/read across
  harness/docs/product/decision/story/source/tests/data/config, excluding
  generated/runtime artifacts (`.conda`, `__pycache__`, `harness.db`,
  `scripts/bin/harness-cli.exe`). Public `input.zip` remains audit-only and
  batch/submission packaging-only, not annotation, dev labels, threshold
  tuning, or per-file output tuning.
- Tuning uses only internal dev data: `data/training/splits/dev.jsonl`, 4
  records. `data/training/configs/tuning.json` declares
  `official_test_usage: forbidden`.
- Selected final configuration is recorded in
  `configs/tuning/selected_thresholds.json`: ICD-10 threshold `0.5`, ICD-10
  max candidates `5`, RxNorm threshold `0.8`, RxNorm max candidates `3`,
  retrieval threshold `0.25` for both. Type thresholds remain
  `deterministic_rule_based` with no learned threshold; macro-F1 safety floor
  is `0.4`.
- `scripts/verify/error_analysis_report.py` now reports
  `threshold_config_alignment: {passed: true, mismatches: []}` and includes the
  persisted threshold config so stale or drifted `selected_thresholds.json`
  blocks finalization.
- Official score before tuning: final `1.0`, text `1.0`, assertions `1.0`,
  candidates `1.0`.
- Official score after selected tuning: final `1.0`, text `1.0`, assertions
  `1.0`, candidates `1.0`. Selection policy kept current defaults when tied
  for top final score on internal dev.
- Threshold sweep: 20 ICD/RxNorm threshold experiments. Strict ICD thresholds
  `0.75` and `1.0` dropped candidate score to `0.8` and final score to `0.92`
  by losing contained multi-code diagnosis candidates; this is recorded as a
  worse-direction experiment.
- Error buckets from `scripts/verify/error_analysis_report.py`:
  extraction/type boundary errors `0`, type confusions `0`, macro F1 `0.8`;
  assertion scope errors `0`; candidate-linking mismatches `0`,
  candidate-set Jaccard `1.0`, retrieval-pool recall `1.0`, candidate-set
  size distribution `{1: 2, 2: 1}`.
- Reviewed examples are empty for extraction/type, assertions, and candidate
  linking because the internal dev fixture has no current errors under the
  selected configuration.
- Leakage guard output for tuning scope:
  `passed: true`, `official_references: 0`, `references_checked: 2`,
  `issues: []`.
- `python -m pytest tests/test_error_analysis.py`: 9 passed, including
  persisted-threshold alignment and drift-failure coverage.
- `python scripts/verify/error_analysis_report.py`: passed with
  `threshold_config_alignment.passed: true`.
- `python scripts/verify/check_test_set_leakage.py --scope tuning`: passed.
- `python scripts/verify/check_us010.py`: unit + report + leakage wrapper
  passed.
- Strict redo verification also passed: `python scripts/verify/check_us007.py`,
  `python scripts/verify/check_us008.py`, `python scripts/verify/check_us009.py`,
  `python scripts/verify/check_us011.py`, `python scripts/verify/check_training_data.py`,
  and `python scripts/verify/run_official_score_simulator.py --fixture tests/fixtures/scoring`.
- `python -m pytest tests`: 113 passed.
- `git diff --check`: exit 0; only pre-existing LF/CRLF warnings were printed.
