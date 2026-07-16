# US-006 Assertions Predictor

Status: implemented

## Product Contract

Predict assertion sets for eligible entities using the official labels:
`isNegated`, `isFamily`, and `isHistorical`.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`

## Acceptance Criteria

- Returns a set, possibly empty, for every entity.
- Only emits assertion labels for `TRIỆU_CHỨNG`, `CHẨN_ĐOÁN`, and `THUỐC`.
- Returns `[]` for lab-name and lab-result entities.
- Supports multiple assertions on one entity.
- Deterministic order: when multiple assertions apply, the output list is always
  ordered `isNegated`, `isFamily`, `isHistorical`, regardless of internal
  discovery order.
- Evaluates Jaccard score and per-label precision/recall/F1.
- Rule/LLM fallback, if present, obeys local-only and <=9B constraints.

## Design Notes

Start with explicit Vietnamese triggers and scope windows. Add learned or LLM
fallback only after rule failures are reviewed.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_assertions.py` |
| Integration | `python scripts/verify/eval_assertions.py` |
| Story wrapper | `python scripts/verify/check_us006.py` |

## Evidence

- Trigger lists implemented in `clinical_nlp/assertions/rule_based.py`:
  negation cues such as `khong`, `khong co`, `phu nhan`; family cues such as
  `me`, `bo`, `gia dinh`; historical cues such as `tien su`, `da tung`,
  `truoc day`.
- Redo audit used full repo text-surface inventory across harness docs,
  product/decision/story docs, source, tests, data, and config. Generated or
  runtime artifacts such as `.conda`, `__pycache__`, `harness.db`, and
  `scripts/bin/harness-cli.exe` were excluded from instruction-source status.
- Family cue matching now avoids treating the negation phrase `khong con` as
  `isFamily`; child/family context remains covered by specific phrases such as
  `con trai`, `con gai`, `con cua`, and `con benh nhan`.
- Rule-only baseline: no LLM fallback is used, so local-only and <=9B runtime
  constraints are satisfied by construction.
- `python -m pytest tests/test_assertions.py`: 8 passed.
- `python scripts/verify/eval_assertions.py`: seed/dev assertion Jaccard `1.0`,
  per-label precision/recall/F1 `1.0` for `isNegated`, `isFamily`, and
  `isHistorical`; scope-error count `0`; missing predictions `0`; extra
  predictions `0`.
- `python scripts/verify/check_us006.py`: unit + integration wrapper passed.
- Downstream verification passed:
  `python scripts/verify/check_training_data.py`,
  `python scripts/verify/check_test_set_leakage.py`,
  `python scripts/verify/check_us007.py`,
  `python scripts/verify/check_us008.py`,
  `python scripts/verify/check_us009.py`, and
  `python scripts/verify/check_us010.py`.
- `python -m pytest tests`: 109 passed.
- Deterministic output-order spot check covered by
  `test_multiple_assertions_use_deterministic_contract_order`.
- Cue-collision regression is covered by
  `test_khong_con_is_negation_not_family_context`; child-family phrase coverage
  is preserved by `test_child_family_context_uses_specific_con_phrase`.
