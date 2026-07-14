# US-001 Official Schema And Output Validator

Status: implemented

## Product Contract

Implement the inferred official JSON entity schema and validators for per-file
outputs and the final submission archive.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`

## Acceptance Criteria

- Entity objects require `text`, `position`, `type`, `assertions`, and
  `candidates`.
- `type` is restricted to the five official Vietnamese labels.
- `position` is `[start, end]` with end-exclusive raw-text character offsets.
- When the raw `.txt` source is available, validator confirms
  `text == raw_text[start:end]`.
- `assertions` accepts only `isNegated`, `isFamily`, and `isHistorical`.
- `candidates` is non-empty only for `CHẨN_ĐOÁN` and `THUỐC`.
- Missing fields are rejected instead of treated as empty.
- Submission validation checks `output.zip/output/*.json` shape.

## Design Notes

If the organizer publishes a stricter sample or validator, update this story and
the product contract before downstream modules continue.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_official_schema.py` |
| Integration | `python scripts/verify/check_submission_package.py --dry-run` |
| Story wrapper | `python scripts/verify/check_us001.py` |

## Evidence

- Unit: `python -m pytest tests/test_official_schema.py` passed with 16 tests.
  Coverage now includes payload array shape, missing/unknown fields, invalid
  type, invalid assertion labels, assertion eligibility and deterministic order,
  invalid candidate placement, duplicate/empty/non-string candidate codes,
  end-exclusive offsets, raw-text slice matching, output archive shape, and
  exact `output/*.json` name matching when an input directory is available.
- Integration: `python scripts/verify/check_submission_package.py --dry-run`
  passed.
- Story wrapper: `python scripts/verify/check_us001.py` passed.
- Harness: `scripts/bin/harness-cli.exe story verify US-001` passed for the
  configured story verification command.
