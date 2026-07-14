# US-005 Entity Extraction And Type Classifier

Status: implemented

## Product Contract

Detect entity spans and assign exactly one official entity type to each span.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`
- `docs/product/data-generation.md`

## Real Data Findings (from public 100-file audit, Day 1)

- Lab mentions frequently follow a strong, extractable pattern: `<English
  abbreviation> (<Vietnamese explanation>) là <value>` (for example `ast
  (aspartate aminotransferase) là 319`, `cea (kháng nguyên ung thư phôi) tăng
  nhẹ lên 4.9`). This is a strong prior for separating `TÊN_XÉT_NGHIỆM` from
  `KẾT_QUẢ_XÉT_NGHIỆM`, not just something the trained model needs to learn from
  scratch.
- 98/100 files use a consistent numbered section template (`Tiền sử bệnh`,
  `Tiền sử bệnh hiện tại`, `Đánh giá tại bệnh viện`, with typos and header
  variants). Which section a span falls under is a useful structural signal for
  which entity type is likely present (for example medications cluster under
  "Thuốc trước khi nhập viện", labs under "Kết quả xét nghiệm").
- A known hard case exists: concatenated vital-sign shorthand with no clear
  delimiters (for example `VS98.3 12987 56 18 99RA`). Treat as a documented
  limitation, not a target for full coverage.
- The current public data is `D:/REsearch/vtar/input.zip`, laid out as
  `input/1.txt` through `input/100.txt`. It is used only for aggregate
  pattern/crash audit, never as labeled extraction data or threshold-tuning
  input.

## Acceptance Criteria

- Supports all five official entity types.
- Preserves raw character offsets and exact output `text`.
- Reports boundary errors separately from type errors.
- Tracks type-confusion rate for high-risk pairs:
  `TÊN_XÉT_NGHIỆM` vs `KẾT_QUẢ_XÉT_NGHIỆM`, and `CHẨN_ĐOÁN` vs
  `TRIỆU_CHỨNG`.
- Reports false-positive rate by type.
- Does not emit relation or patient-info entities.
- **Rule-based pre-pass for lab pairs:** a regex/rule component detects the
  `<abbreviation> (<Vietnamese explanation>) là <value>` pattern (and close
  variants) as a candidate signal feeding into, or validated against, the
  learned model output for `TÊN_XÉT_NGHIỆM`/`KẾT_QUẢ_XÉT_NGHIỆM` pairs — this is
  not required to fully replace the model, but must be implemented and measured
  as a component, not skipped in favor of a pure model-only approach.
- **Section-header-aware feature (fuzzy-matched):** the extractor has access to
  a fuzzy-matched section-header signal (tolerant of spelling variants such as
  "Bệnh sử hin tại") usable as an auxiliary feature or post-hoc filter, not a
  hard requirement gate.
- The vital-sign shorthand hard case is explicitly out of the main effort
  target: it may be left partially unhandled, but this must be a documented,
  intentional scope decision rather than a silent gap discovered later.

## Design Notes

Because wrong type receives zero credit, conservative per-type thresholds may be
better than noisy recall for ambiguous classes.

**Schedule safety signal (advisory, not a scoring target):** the official score
simulator (US-002/US-010) is the real optimization target, not module-level F1.
That said, if macro F1 on the seed/dev set falls below roughly 0.4 after initial
training, treat it as a signal to pause and investigate before proceeding to
US-006/US-007 — building assertions and candidate linking on a badly broken
extraction layer wastes downstream effort. This is a schedule circuit-breaker,
not an acceptance gate, and should not be tuned toward as a target itself.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_entity_extraction.py` |
| Integration | `python scripts/verify/eval_extraction.py` |
| Story wrapper | `python scripts/verify/check_us005.py` |

## Evidence

- Extractor remains a conservative local rule baseline built from terminology
  resources plus seed/silver phrases. It does not emit relation, patient-info,
  KG, or causal entities.
- Lab pre-pass now exposes `extract_lab_prepass_entities()` and handles both
  colon-adjacent lab pairs (`NEUT%: 76,4`) and public-style explanation/value
  pairs such as `ast (aspartate aminotransferase) là 319` and
  `cea (...) tăng nhẹ lên 4.9`.
- Section-header feature now exposes `detect_section_cues()` and
  `section_cue_at()`. It fuzzy-matches numbered headers such as
  `Bệnh sử hin tại`, `Kết quả xét nghiệm`, `Thuốc trước khi nhập viện`, and
  `Đánh giá tại bệnh viện` into coarse labels usable by the extractor or later
  model features.
- Redo audit used full repo text-surface inventory across harness docs,
  product/decision/story docs, source, tests, data, and config. Generated or
  runtime artifacts such as `.conda`, `__pycache__`, `harness.db`, and
  `scripts/bin/harness-cli.exe` were excluded from instruction-source status.
- Section cue precedence now classifies the public-template header
  `Tien su benh hien tai` as `current_history` before falling back to generic
  `history`, while preserving `Tien su benh` as `history` and
  `Tien su gia dinh` as `family_history`.
- Official-task terminology examples added in US-004 are extracted as spans
  with raw offsets, including `bệnh trào ngược dạ dày - thực quản`,
  `Chlorpheniramine`, and `Capsaicin`.
- `eval_extraction.py` now reports a separate `lab_prepass` exact-match
  component over `TÊN_XÉT_NGHIỆM` and `KẾT_QUẢ_XÉT_NGHIỆM`, alongside overall
  per-type F1, boundary errors, high-risk type confusions, and false-positive
  rates.
- Seed/dev diagnostics after revision: macro F1 `1.0`, micro F1 `1.0`, no
  boundary errors, no high-risk type confusions, no false-positive examples.
  Lab pre-pass component: precision `1.0`, recall `1.0`, F1 `1.0`, 6 exact
  lab-name/lab-result true positives on internal seed/dev.
- Public `input.zip` crash/format audit only: 100 files processed, 0 extraction
  crashes, 98 files with section cues, 108 predicted entities total, max 9
  entities per file. These predictions were not used as labels or tuning data.
- Vital-sign shorthand remains an intentional limitation. The extractor checks
  crash safety on public files but does not attempt to fully parse concatenated
  vital signs in this story.
- Verification passed: `python -m pytest tests/test_entity_extraction.py` (11
  passed), `python scripts/verify/eval_extraction.py`,
  `python scripts/verify/check_training_data.py`,
  `python scripts/verify/check_test_set_leakage.py`,
  `python scripts/verify/check_us005.py`, downstream
  `python scripts/verify/check_us006.py`,
  `python scripts/verify/check_us007.py`,
  `python scripts/verify/check_us008.py`,
  `python scripts/verify/check_us010.py`, and `python -m pytest tests` (107
  passed).
