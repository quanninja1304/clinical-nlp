# US-010 End-To-End CLI/API And Demo

## Status

planned

## Lane

normal

## Product Contract

Provide a repeatable end-to-end entrypoint from raw clinical text to structured output, evaluation artifacts, and optional graph or analytics outputs.

## Relevant Product Docs

- `docs/product/clinical-nlp-overview.md`
- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`
- `docs/product/kg-and-analytics.md`

## Acceptance Criteria

- A single command can run the pipeline on a small fixture batch.
- Edge cases do not crash the pipeline: empty note, no-entity note, mixed-language note.
- End-to-end latency and crash rate are reported.
- Demo/report artifacts summarize metrics, ablations, limitations, and next work.

## Design Notes

- CLI comes before UI.
- API or UI can be added after the CLI is stable.

## Validation

| Layer | Expected proof |
| --- | --- |
| Unit | none |
| Integration | `python scripts/verify/eval_end_to_end.py` |
| E2E | `python scripts/verify/smoke_demo.py` |
| Platform | none |

## Harness Delta

None expected.

## Evidence

Pending implementation.
