# US-002 Offset-Preserving Preprocessing

## Status

planned

## Lane

normal

## Product Contract

Implement preprocessing that segments and normalizes clinical text while preserving a reliable mapping back to raw character offsets.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`

## Acceptance Criteria

- Empty notes, mixed Vietnamese/English notes, and notes with no entities do not crash.
- Sentence or paragraph segmentation preserves original text ranges.
- Normalization does not destroy the ability to map output spans back to raw text.
- Common abbreviations can be expanded without replacing the original provenance.

## Design Notes

- Preprocessing is a boundary layer.
- Inner modules should consume typed document objects, not raw ad hoc strings.

## Validation

| Layer | Expected proof |
| --- | --- |
| Unit | `python -m pytest tests/test_preprocessing.py` |
| Integration | none |
| E2E | none |
| Platform | none |

## Harness Delta

None expected.

## Evidence

Pending implementation.
