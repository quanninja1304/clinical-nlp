# US-002 Official Score Simulator

Status: implemented

## Product Contract

Implement a dev-set scorer that follows the official formula as closely as the
public task statement allows.

## Relevant Product Docs

- `docs/product/evaluation.md`
- `docs/product/pipeline-contract.md`

## Acceptance Criteria

- Reports `text_score`, `assertions_score`, `candidates_score`, and
  `final_score`.
- Uses WER-style text comparison for entity text.
- Uses Jaccard similarity for assertion sets.
- Uses weighted Jaccard similarity for candidate sets.
- Treats wrong entity type as zero-credit rather than partial credit.
- Produces per-type and per-module breakdowns for debugging.

## Design Notes

The scorer is the optimization target for tuning. F1, Accuracy@k, and latency
are diagnostics, not replacements for the official score simulator.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_official_scorer.py` |
| Integration | `python scripts/verify/run_official_score_simulator.py --fixture tests/fixtures/scoring` |
| Story | `python scripts/verify/check_us002.py` |

## Evidence

- Unit: `python -m pytest tests/test_official_scorer.py` passed with 13 tests.
- Integration: `python scripts/verify/run_official_score_simulator.py --fixture
  tests/fixtures/scoring` passed and printed overall/per-type/per-module
  breakdowns.
- Story: `python scripts/verify/check_us002.py` passed.
- Regression: `python -m pytest tests` passed with full suite coverage across schema and
  scorer coverage.
- Fixture cases cover exact match, wrong type, empty assertions, multi-code
  candidates, and extra predicted candidate codes.
- Added explicit regression proof for WER-style partial text credit,
  weighted missed multi-code candidates, all official per-type buckets, and
  schema rejection before scoring invalid gold or predicted payloads.
