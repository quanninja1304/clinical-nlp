# US-013 Neural NER Fine-Tune (Lab-Only)

Status: planned

## Product Contract

Replace the rule-based entity extraction baseline (US-005) with a fine-tuned
neural model for the five official entity types, while preserving the
rule-based component as a fallback/ablation baseline rather than deleting it.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`
- `docs/product/data-generation.md`
- `docs/product/runtime-and-reproducibility.md`

## Dependencies

- Requires US-003 (training/dev data) with sufficient seed/silver examples per
  entity type.
- Requires US-004 (terminology tables) only indirectly, via data generated in
  US-003.
- Supersedes the neural-quality target of US-005; the rule-based extractor and
  lab-pattern pre-pass built in US-005 are **not replaced or removed** — they
  remain as (a) a documented baseline for ablation comparison and (b) a
  candidate signal/fallback the neural model's output can be combined with,
  especially for the strong lab-pair regex pattern already shown to work well
  on real data.
- Must run on the lab PC (RTX 3090). This story cannot be meaningfully
  completed on a laptop without a comparable GPU.

## Real Data Findings (carried over from US-003/US-005 audit)

The public 100-file audit found a consistent numbered section template (98/100
files), English generic drug names with English dosage/route/frequency, and a
strong lab pattern `<abbreviation> (<Vietnamese explanation>) là <value>`.
These structural regularities should inform training data augmentation and
error analysis for the neural model, not just the rule-based baseline.

## Acceptance Criteria

- Model is self-hosted and at most 9B parameters (register it in the runtime
  config per US-009's schema: `model_name`, `parameter_count`, `source`,
  `local_path`); a smaller encoder-only model (for example a PhoBERT-scale
  token classifier) is expected and preferred here, not a 9B model — the 9B
  ceiling is a hard maximum, not a target size.
- Supports all five official entity types with BIO-style or equivalent span
  tagging, producing output matching the US-001 entity schema (`text`,
  `position`, `type`, plus placeholders for `assertions`/`candidates` filled by
  later stages).
- Preserves raw character offsets and exact output `text` per the offset rules
  in `pipeline-contract.md` (offsets always refer to the original raw `.txt`,
  not any normalized intermediate form).
- Reports the same diagnostic breakdown required in US-005: boundary errors vs
  type errors, type-confusion rate for `TÊN_XÉT_NGHIỆM` vs
  `KẾT_QUẢ_XÉT_NGHIỆM` and `CHẨN_ĐOÁN` vs `TRIỆU_CHỨNG`, and false-positive rate
  by type.
- **Ablation requirement:** report rule-based-only (US-005) vs neural-only vs
  neural+rule-hybrid (for example neural output validated/boosted by the lab
  regex pre-pass) on the same dev set, using the official score simulator
  (US-002) `text_score` component at minimum, not just raw F1 — since WER on
  extracted text spans, not F1, is what actually contributes to `final_score`.
- Training and inference both run locally on the lab GPU; no network calls
  required at inference time.
- If the neural model underperforms the rule-based baseline on the dev-set
  simulator score, this must be reported explicitly as a finding, and the
  hybrid or rule-based path may be kept as the shipped component instead —
  do not force-adopt the neural model if it is not actually better.

## Design Notes

Start with a smaller, well-understood encoder architecture before considering
anything closer to the 9B ceiling; token classification for 5 entity types does
not usually need a large decoder-only model, and a smaller model is faster to
iterate on within the lab GPU's shared-access time constraints. Reserve budget
for at least one hyperparameter/data-size ablation pass, since the seed/dev set
built in US-003 is likely to be small.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_ner_neural.py` |
| Integration | `python scripts/verify/eval_extraction.py --model neural` |
| Integration | `python scripts/verify/eval_extraction.py --model rule_neural_hybrid` |

## Evidence

Record per-type metrics for rule-only, neural-only, and hybrid configurations;
confusion tables; false-positive review; training data size and class
distribution used; and the final configuration decision with justification
(including the case where rule-based or hybrid is kept over pure neural).
