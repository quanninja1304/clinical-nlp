# US-007 Candidate-Set Linker

Status: implemented

## Product Contract

Return calibrated ICD-10 or RxNorm candidate sets for eligible entity types.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`
- `docs/product/runtime-and-reproducibility.md`

## Real Data Findings (from public 100-file audit, Day 1)

Medication mentions in the real data are typically English generic drug names
with English dosage/route/frequency in the same span (`metoprolol 25mg po
bid`). Since RxNorm terms are also English, `THUỐC` linking is expected to be
meaningfully easier than initially planned — direct or fuzzy English string
matching should give a reasonable baseline without heavy cross-lingual work.

Diagnosis mentions are Vietnamese medical terminology while ICD-10 source terms
are English, so `CHẨN_ĐOÁN` linking remains the harder half of this story and
should receive more tuning effort and dev-set attention than medication
linking. Do not split effort evenly between the two — the difficulty is
asymmetric.

## Acceptance Criteria

- `CHẨN_ĐOÁN` entities link only to ICD-10 candidates.
- `THUỐC` entities link only to RxNorm candidates.
- Other entity types always receive `[]`.
- ICD-10 and RxNorm use separate indexes, thresholds, and max candidate counts.
- **Deterministic order:** candidates are sorted by descending score; ties are
  broken by ascending alphabetical code order. This does not affect Jaccard
  scoring but keeps output diffs and debugging stable across runs.
- Candidate-set Jaccard is measured on the dev set, **reported separately for
  ICD-10 (`CHẨN_ĐOÁN`) and RxNorm (`THUỐC`)** so the expected difficulty
  asymmetry can be confirmed or corrected against real behavior rather than
  assumed.
- Retrieval-pool recall is reported separately from final set quality.
- Output is deterministic (same input produces the same candidate set and order
  on every run).

## Design Notes

Optimize expected Jaccard, not top-1 accuracy. Returning too many wrong codes is
also harmful, so thresholds must be calibrated on dev data. Given the
medication/diagnosis difficulty asymmetry found in the real data audit, prefer
spending extra tuning time on the ICD-10/diagnosis side once both linkers have a
working baseline, rather than continuing to refine medication linking past the
point of diminishing returns.

## Implementation Notes

- RxNorm candidate lookup evaluates the original normalized medication span plus
  a medication-name variant with leading administration verbs and trailing
  dosage/route/frequency tokens removed; raw entity text and offsets are not
  changed.
- ICD-10 candidate lookup keeps the direct terminology/alias bridge path, with
  deterministic score-desc/code-asc ordering.
- `input.zip` was used only for aggregate structural/pattern guidance
  (`metoprolol 25mg po bid` style medication spans), not for annotation,
  dev-labeling, or threshold tuning.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_candidate_linking.py` |
| Integration | `python scripts/verify/eval_candidate_linking.py` |
| Harness | `python scripts/verify/check_us007.py` |

## Evidence

- Redo scope on 2026-07-13: repo text surface was inventoried/read across
  harness/docs/product/decision/story/source/tests/data/config, excluding
  generated/runtime artifacts (`.conda`, `__pycache__`, `harness.db`,
  `scripts/bin/harness-cli.exe`). `input.zip` remains audit-only and was not used
  for annotation, dev labels, threshold tuning, or per-file output tuning.
- `python -m pytest tests/test_candidate_linking.py`: 10 passed, including
  medication spans with dosage/route/frequency, deterministic GERD multi-code
  ICD ordering, and duplicate terminology-entry dedupe to one best-scored code.
- `python scripts/verify/eval_candidate_linking.py`: candidate-set Jaccard 1.0,
  retrieval-pool recall 1.0, 5 evaluated linked entities, 0 mismatches.
- Strict redo verification also passed: `python scripts/verify/check_us007.py`,
  downstream `check_us008.py` and `check_us010.py`, training data and leakage
  guards, and `python -m pytest tests` with 110 passed.
- Per-terminology report: ICD-10 Jaccard 1.0 / retrieval recall 1.0 across 3
  items; RxNorm Jaccard 1.0 / retrieval recall 1.0 across 2 items.
- Candidate-set size analysis: overall size histogram `{1: 4, 2: 1}`; ICD-10
  `{1: 2, 2: 1}`; RxNorm `{1: 2}`.
- Threshold sweep: ICD-10 remains 1.0 at thresholds 0.25 and 0.5, then drops to
  0.6667 at 0.75/1.0; RxNorm remains 1.0 across 0.25, 0.5, 0.75, and 1.0 on
  seed/dev. The tiny seed/dev fixture does not show lower final RxNorm quality,
  but it does preserve the expected asymmetric tuning pressure: diagnosis is
  more threshold-sensitive, while medication generic-name matching is stable
  once dosage context is stripped.
