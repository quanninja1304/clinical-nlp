# US-012 Final Submission Freeze And Production Run

Status: in progress

## Product Contract

Produce the actual submission artifact from the official 100-file test set
using the finished pipeline, validate it end-to-end one final time, and freeze
the exact code/data/model version that produced it — separate from any dev-time
or debug-time run.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`
- `docs/product/runtime-and-reproducibility.md`

## Why This Story Exists

Every prior story validates against dev/seed/silver data or partial batches.
None of them own the specific act of "run once, for real, on the official test
set, and freeze exactly what produced the result." Without this story, there is
no explicit checkpoint guaranteeing the submitted `output.zip` is reproducible
later if the team is selected for top-15 review, especially if development
continues after the nominal submission point.

## Dependencies

Requires US-001 (validator), US-002 (score simulator, for a final dev-set sanity
check only — never run against official test labels, since none exist), US-005
through US-008 (full pipeline), US-009 (runtime guard), and US-011
(reproducibility package) to be implemented and passing.

## Acceptance Criteria

- A single production run processes all 100 official `test/input/*.txt` files
  through the finished pipeline (US-008) and produces `output.zip` with
  `output/1.json` through `output/100.json`.
- Crash rate on this run is 0%.
- The freshly produced `output.zip` passes the US-001 schema and
  submission-structure validator with no exceptions.
- The runtime guard (US-009) is re-run at the moment of this production run, not
  only earlier in development, and passes.
- **Version freeze:** the exact state used to produce this submission is
  recorded, including at minimum:
  - git commit hash (or equivalent) of the code
  - identifying reference (hash or version tag) of the training/dev data used
  - model weight checksums or version identifiers for every model in the
    runtime registry (per US-009's model config)
- A re-run from the frozen version (clean checkout, documented setup from
  US-011's README) reproduces the same `output.zip` content — exact byte-for-byte
  match is ideal; at minimum, identical entities per file are required, since
  nondeterminism in model inference is possible but should be bounded and
  understood if present.
- The submission moment is logged (timestamp, and a note of the submission
  channel/method used if applicable), separate from ordinary development
  commits.

## Design Notes

This story should run late, only after the rest of the pipeline is stable — but
it should not be treated as an afterthought squeezed in at the very end. Do a
dry run of this story earlier (for example mid-way through Week 3) against a
smaller subset to catch packaging or environment issues before the real
official run, then repeat properly for the actual frozen submission once the
pipeline is final.

If development continues after this story is completed (for example bonus work
listed as "Explicitly Out Of Core" in the epic README), that later work must not
silently move the frozen version. Any further changes require either a new
version freeze (if resubmission is possible/needed) or an explicit note that the
originally frozen version remains the one on record for review.

## Verification

| Level | Command |
|---|---|
| Integration | `python scripts/verify/check_submission_package.py` |
| Integration | `python scripts/verify/check_runtime_constraints.py` |
| Unit | `python -m pytest tests/test_submission_freeze.py` |
| E2E | `python scripts/verify/run_production_submission.py --input-zip input.zip --output-dir output --zip-path output.zip --report-path runs/us012-production-run.json` |
| E2E | `python scripts/verify/reproduce_from_freeze.py --input-zip input.zip --reference-report runs/us012-production-run.json --report-path runs/us012-reproduction.json` |
| Story wrapper | `python scripts/verify/check_us012.py --evidence-only` |

## Evidence

Record the production run log, validator pass output, runtime guard pass
output, the frozen version manifest (commit hash, data reference, model
checksums), and the reproduction-check result comparing a clean re-run against
the originally frozen `output.zip`.

The tooling commit and the final evidence commit are deliberately separate.
The production run is executed from a clean worktree at the immutable tooling
commit; the later evidence file records that commit. This avoids the impossible
self-reference of asking a commit to contain its own hash.
