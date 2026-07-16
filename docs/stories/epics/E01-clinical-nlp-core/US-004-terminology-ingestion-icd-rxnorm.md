# US-004 Terminology Ingestion ICD/RxNorm

Status: implemented

## Product Contract

Build local terminology tables and indexes for ICD-10 diagnosis candidates and
RxNorm medication candidates.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/data-generation.md`
- `docs/product/runtime-and-reproducibility.md`

## Dependencies

This story has no upstream dependency, but it is upstream of US-003: gold
candidate labeling in US-003 cannot proceed until at least a minimal ICD-10 and
RxNorm term table exists here. Prioritize getting a working, even partial,
terminology table available early rather than fully polishing it before US-003
needs it — a minimal usable table unblocks US-003 sooner than a complete one
finished later.

## Real Data Findings (from public 100-file audit, Day 1)

Medication mentions in the real data are typically written as English generic
drug names (`metoprolol`, `aspirin`, `doxycycline`), often with English
dosage/route/frequency in the same span. Since RxNorm is also English, this
means direct or fuzzy English string matching against RxNorm terms is likely to
work reasonably well without a Vietnamese-English bridge layer for medications.

Diagnosis mentions, by contrast, are Vietnamese medical terminology (for
example "hội chứng não gan", "bệnh trào ngược dạ dày - thực quản"), while
ICD-10 source terms are English — this direction genuinely needs a
Vietnamese-English bridge (translated terms, multilingual embeddings, or a
curated alias table), and should be treated as the harder half of this story.

The current public data drop is `D:/REsearch/vtar/input.zip`, with files laid
out as `input/1.txt` through `input/100.txt` inside the zip. It is used only for
aggregate structural/string-presence audit. No public file is assigned labels,
converted into terminology gold, or used to tune thresholds.

## Acceptance Criteria

- ICD-10 terms are parsed into code, preferred name, and synonyms where
  available.
- RxNorm terms are parsed into code, preferred name, and synonyms where
  available.
- Vietnamese aliases or bridge terms are recorded with provenance, with priority
  given to disease/ICD-10 bridging effort over medication/RxNorm bridging,
  since medication mentions are already close to English RxNorm naming.
- Index build is deterministic and local.
- Linker input resources do not require network access at inference time.

## Design Notes

Keep ICD-10 and RxNorm indexes separate so thresholds and candidate-set sizes can
be calibrated independently. Given the asymmetry above, it is reasonable to
spend less time on medication string-matching robustness and more time on
disease term bridging quality, rather than splitting effort evenly.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_terminology.py` |
| Integration | `python scripts/verify/check_terminology_index.py` |
| Story wrapper | `python scripts/verify/check_us004.py` |

## Evidence

- Local resource files remain TSV-only and inference-local:
  `data/terminology/minimal/icd10_terms.tsv`,
  `data/terminology/minimal/rxnorm_terms.tsv`, and
  `data/terminology/minimal/aliases.tsv`.
- ICD-10 table now has 5 terms and 20 indexed names. Sources:
  `ICD-10 local minimal fixture` and
  `ICD-10 official task example fixture`. The added official-task example
  rows are `K21.0` and `K21.9` for gastro-esophageal reflux disease, matching
  the task example's multi-code diagnosis.
- RxNorm table now has 5 terms and 13 indexed names. Sources:
  `RxNorm local minimal fixture` and
  `RxNorm official task example fixture`. The added official-task example
  rows are Chlorpheniramine `360047` and Capsaicin `1660761`.
- Vietnamese bridge aliases are recorded with provenance. ICD-10 has 7 aliases
  across `manual_vi_bridge_us004_fixture` and
  `official_task_example_vi_bridge`; RxNorm has 3 aliases because medication
  surfaces are already close to English generic names.
- Public audit was aggregate-only. Known surface presence in
  `D:/REsearch/vtar/input.zip` confirmed the expected asymmetry: English drug
  surfaces such as `aspirin`, `metoprolol`, `doxycycline`, and
  `morphin/morphine` occur, while Vietnamese diagnosis aliases such as
  `viêm phổi`, `đái tháo đường`, `đau đầu`, `trào ngược`, and
  `hội chứng não gan` also occur. These counts were not converted into labels
  or code assignments.
- Ingestion now rejects aliases that reference codes missing from the loaded
  terminology table, reports alias counts/provenance in each index manifest,
  and normalizes hyphen/slash/parenthesis punctuation for terminology lookup.
- Redo audit used full repo text-surface inventory across harness docs,
  product/decision/story docs, source, tests, data, and config. Generated or
  runtime artifacts such as `.conda`, `__pycache__`, `harness.db`, and
  `scripts/bin/harness-cli.exe` were excluded from instruction-source status.
- Alias TSV validation now rejects unsupported alias terminology names and
  duplicate alias rows before index build, keeping ICD-10 and RxNorm alias
  provenance deterministic.
- `scripts/verify/check_terminology_index.py` validates separate ICD-10 and
  RxNorm indexes, no-network manifests, and sample lookups for `đau đầu`,
  `bệnh trào ngược dạ dày thực quản`, `paracetamol`, `chlorpheniramine`, and
  `capsaicin`.
- Verification passed: `python -m pytest tests/test_terminology.py` (14
  passed), `python scripts/verify/check_terminology_index.py`,
  `python scripts/verify/check_us004.py`, downstream
  `python scripts/verify/check_training_data.py`,
  `python scripts/verify/eval_candidate_linking.py`,
  `python scripts/verify/check_us007.py`,
  `python scripts/verify/check_us010.py`, and `python -m pytest tests` (106
  passed).
