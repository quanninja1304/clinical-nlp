# Evaluation Contract

## Official Score Simulator

The internal scorer must approximate the official Round 1 scoring formula:

```text
final_score = 0.3 * text_score
            + 0.3 * assertions_score
            + 0.4 * candidates_score
```

Where:

- `text_score` is based on WER over predicted entity text.
- `assertions_score` is average Jaccard similarity over assertion sets.
- `candidates_score` is Jaccard similarity over candidate sets, weighted by the
  number of ground-truth candidates per sample.

The simulator is the primary optimization target for dev-set tuning. Traditional
module metrics are diagnostic only.

## Type Error Rule

If a predicted entity has the right text but the wrong `type`, it should not be
treated as a partially correct match. The scorer should count it as a missed
gold entity plus an extra predicted entity when possible, matching the task
warning that wrong type receives zero credit.

## Diagnostic Metrics

Entity extraction and typing:

- entity-level micro and macro F1
- F1 by official entity type
- type-confusion rate for exact-boundary matches
- false positive rate by type
- over-extraction and under-extraction review

Assertions:

- Jaccard score by assertion label
- precision/recall/F1 for `isNegated`, `isFamily`, and `isHistorical`
- scope-error review for trigger-based rules

Candidate linking:

- candidate-set Jaccard
- recall of gold code in retrieval pool
- precision by returned set size
- Accuracy@1 and Accuracy@5 only as retrieval/rerank debug metrics

End-to-end:

- official simulator breakdown
- batch crash rate
- schema validation failure rate
- output package validation
- latency per note as a secondary operational signal

## Schedule Safety Floors

These floors are sanity checks, not final quality targets. Do not optimize
directly for them and do not treat passing them as success. If a floor is missed,
pause downstream work long enough to understand whether the pipeline foundation
is broken.

- If initial extraction macro F1 on the seed/dev set is below roughly `0.4`
  after the first supervised baseline, investigate before building heavily on
  assertions or candidate linking.
- If exact-boundary type-confusion is concentrated in
  `TÊN_XÉT_NGHIỆM` vs `KẾT_QUẢ_XÉT_NGHIỆM` or `CHẨN_ĐOÁN` vs `TRIỆU_CHỨNG`,
  fix typing rules, labels, or thresholds before tuning downstream modules.
- If candidate-linking dev Jaccard is low because the gold code is absent from
  the retrieval pool, fix terminology coverage or retrieval before tuning set
  size thresholds.

The official score simulator remains the main optimization target once enough
pipeline components exist to run it end to end.

## Acceptance Gates

- Schema validator rejects missing fields, wrong field types, invalid entity
  types, invalid assertion labels, invalid offsets, and invalid candidate
  placement.
- Official score simulator exists before threshold tuning begins.
- Crash rate on the 100 official test files is 0%.
- Type-confusion rate is reviewed separately for
  `TÊN_XÉT_NGHIỆM` vs `KẾT_QUẢ_XÉT_NGHIỆM` and `CHẨN_ĐOÁN` vs `TRIỆU_CHỨNG`.
- Candidate-set Jaccard is measured separately for ICD-10 and RxNorm.
- Schedule safety floors are reviewed before a story moves downstream.
- Any threshold tuning is performed only on the internal dev set, never on the
  unlabeled official test files.

## Manual Review

Manual spot checks are valid evidence when labels are missing, but they must
record:

- sample count
- selection method
- fields reviewed
- observed failure modes
- whether evidence is gold, silver, or exploratory
- whether any official test examples were only used for crash/format audit
