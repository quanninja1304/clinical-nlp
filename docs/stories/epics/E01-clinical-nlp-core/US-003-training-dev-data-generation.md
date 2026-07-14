# US-003 Training And Dev Data Generation

Status: implemented

## Product Contract

Create reproducible Vietnamese training and dev data for extraction, typing,
assertions, and candidate linking without labeling or tuning on official test
files.

## Relevant Product Docs

- `docs/product/data-generation.md`
- `docs/product/runtime-and-reproducibility.md`

## Dependencies

Gold `candidates` labels (ICD-10 for diagnoses, RxNorm for medications) require
a real terminology lookup to annotate against. At minimum, a working ICD-10 and
RxNorm term table from US-004 must exist before gold candidate labels are
assigned in this story. Entity span, type, and assertion annotation can start
independently of US-004, but candidate labeling is blocked on it.

## Real Data Findings (from public 100-file audit, Day 1)

An audit of the official public test files (used only for structural/format
inspection, never for labels or tuning) found:

- The current public data is `D:/REsearch/vtar/input.zip`, with files laid out
  as `input/1.txt` through `input/100.txt` inside the zip. This replaces the
  earlier path-only assumption that public inputs always appear as
  `test/input/*.txt`.

- 98/100 files use a consistent numbered section template resembling a
  translated discharge summary: `1. Tiền sử bệnh`, `2. Tiền sử bệnh hiện tại`,
  `3. Đánh giá tại bệnh viện`, with header text variants and occasional typos
  (for example "Bệnh sử hin tại"). Mean length ~1323 characters, median 1229,
  range 136-4428.
- Medication mentions are typically written as English generic names with
  English dosage/route/frequency (`metoprolol 25mg po bid`, `aspirin 325mg hằng
  ngày`).
- Lab mentions frequently follow the pattern `<English abbreviation> (<Vietnamese
  explanation>) là <value>`, for example `ast (aspartate aminotransferase) là
  319`.
- A known hard case exists: concatenated vital-sign shorthand with no clear
  delimiters (for example `VS98.3 12987 56 18 99RA`). Low frequency, high
  difficulty — treat as a documented limitation rather than a target to fully
  solve.

## Acceptance Criteria

- Seed/dev examples cover all five official entity types.
- Data includes assertion cases for `isNegated`, `isFamily`, and
  `isHistorical`.
- Data includes ICD-10 and RxNorm candidate labels where applicable (blocked on
  US-004 terminology tables per Dependencies above).
- **Template-aware augmentation:** seed/dev/silver examples are generated using
  the real section-template structure observed in the public audit (numbered
  sections, consistent headers with realistic spelling variants) rather than
  generic free-form paraphrasing. Entity content (disease names, drug names,
  lab names/values, symptoms) is swapped inside the real template shape so that
  the augmented distribution matches the real submission distribution more
  closely.
- Seed/dev length and structural distribution (section presence, rough length
  range) is compared against the real audit numbers above and should not diverge
  wildly from them.
- At least a few examples explicitly cover English-generic-name medication
  mentions with dosage/route/frequency, and the lab abbreviation-plus-Vietnamese-
  explanation pattern, since these are common and structurally predictable in
  the real data.
- The vital-sign shorthand hard case is represented in at least one `audit` or
  `exploratory` example with a documented note that it is a known limitation,
  not necessarily solved by the MVP.
- Gold, silver, and exploratory examples are separated.
- Official test files are never annotated or used as dev labels.
- **Automated test-set leakage guard:** a script scans training/annotation
  code and data-generation scripts for any reference to the official test input
  path (for example `test/input/`, `input/*.txt`, or
  `*input.zip::input/*.txt`) used in a labeling, training, or threshold-tuning
  context. The guard fails if such a reference is found outside the explicitly
  permitted `audit` split (format/crash checking only). This is checked
  automatically, not left to manual discipline alone.
- Data sources and generation commands are documented.

## Design Notes

Prefer a smaller trusted dev set over a larger noisy one for threshold tuning.
Silver labels should be useful for training but must remain provenance-marked.
Because the real test distribution is unusually templated for "free-form" text,
augmentation that respects the template shape is expected to generalize better
than generic paraphrase-based augmentation — prioritize it accordingly.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_data_schema.py` |
| Integration | `python scripts/verify/check_training_data.py` |
| Integration | `python scripts/verify/check_test_set_leakage.py` |
| Story wrapper | `python scripts/verify/check_us003.py` |

## Evidence

- Public-data audit source: `D:/REsearch/vtar/input.zip` with zip layout
  `input/1.txt..input/100.txt`. It is recorded only as an unlabeled audit
  reference in `data/training/splits/audit.jsonl` and allowlisted in
  `data/training/manifest.json`.
- Public-data audit stats in manifest: 100 files, 98 numbered-header files, 74
  files with at least 3 headers, character range 136-4428, mean 1323.4, median
  1222.5, 15 dosage-pattern files, 1 lab explanation/value pattern under the
  conservative audit regex, and 1 vital-sign shorthand case.
- Seed/dev/silver fixtures were rewritten as template-aware numbered-section
  examples. Non-empty seed/dev/silver template counts: seed 2/2, dev 3/3,
  silver 1/1. The empty dev record remains for crash/entity-free coverage.
- Coverage after revision: split counts audit 1, dev 4, seed 2, silver 1;
  entity counts CHẨN_ĐOÁN 3, KẾT_QUẢ_XÉT_NGHIỆM 3, THUỐC 3, TRIỆU_CHỨNG 4,
  TÊN_XÉT_NGHIỆM 3; assertion counts isNegated 2, isFamily 1, isHistorical 1;
  candidate-label entities CHẨN_ĐOÁN 3 and THUỐC 3.
- Gold seed/dev coverage is now reported and validated separately from silver:
  entity counts CHáº¨N_ÄOÃN 3, Káº¾T_QUáº¢_XÃ‰T_NGHIá»†M 3, THUá»C 2, TRIá»†U_CHá»¨NG 2,
  TÃŠN_XÃ‰T_NGHIá»†M 3; assertion counts isNegated 1, isFamily 1,
  isHistorical 1; candidate-label entities CHáº¨N_ÄOÃN 3 and THUá»C 2.
  A regression test fails if silver-only records satisfy required seed/dev gold
  coverage.
- Leakage guard now treats `input/*.txt` and `*input.zip::input/*.txt` as
  official test paths. Default US-003 data has exactly 1 official reference,
  allowed only as unlabeled audit metadata; tuning scope has 0 official
  references.
- A small lab-pattern extractor rule was added for
  `<abbreviation> (<explanation>) là <value>` so downstream diagnostics can read
  the updated dev fixture without treating medication dosages as lab values.
- Verification passed: `python -m pytest tests/test_data_schema.py` (10 passed),
  `python scripts/verify/check_training_data.py`,
  `python scripts/verify/check_test_set_leakage.py`,
  `python scripts/verify/check_us003.py`, downstream
  `eval_extraction.py`, `eval_assertions.py`, `eval_candidate_linking.py`,
  `check_us005.py`, `check_us006.py`, `check_us007.py`, `check_us010.py`, and
  `python -m pytest tests` (104 passed).
