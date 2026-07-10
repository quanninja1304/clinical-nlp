# US-009 Cohort And Causal Analytics Demo

## Status

planned

## Lane

normal

## Product Contract

Demonstrate downstream cohort and causal analytics from structured clinical records while keeping causal claims clearly bounded.

## Relevant Product Docs

- `docs/product/kg-and-analytics.md`
- `docs/product/evaluation.md`

## Acceptance Criteria

- Cohort table can be constructed from canonical tables or KG queries.
- At least one analytics question is documented with treatment, outcome, and confounders.
- If causal inference is used, assumptions and refutation results are reported.
- Output is labeled as a methodological demo, not a clinical recommendation.

## Design Notes

- Prefer descriptive cohort analytics if data lacks treatment/outcome/confounder quality.
- Semi-synthetic data is allowed only when clearly labeled.

## Validation

| Layer | Expected proof |
| --- | --- |
| Unit | `python -m pytest tests/test_cohort.py` |
| Integration | `python scripts/verify/eval_analytics.py` |
| E2E | none |
| Platform | none |

## Harness Delta

None expected.

## Evidence

Pending implementation.
