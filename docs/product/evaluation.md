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
- micro and macro F1 plus exact match over the full three-flag set
- official simulator `assertions_score`
- LLM JSON/schema validity, exact batch-ID-integrity failure rate, and
  confidence-gated fallback invocation rate when the US-014 arm is evaluated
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

Neural NER changes additionally require a same-record dev ablation covering
`rule`, strict `neural`, and `rule_neural_hybrid`. Each arm must report the
official simulator `text_score` as well as extraction F1, boundary errors,
normalized high-risk type-confusion rates, and false-positive rate by type.
If neural scores below rule, record that finding and keep rule or hybrid as the
shipped component instead of force-adopting the neural checkpoint.

## Recorded US-013 Dev Ablation

Two training-length arms used the same `seed`+`silver` inputs, deterministic
seed, and learning rate `5e-5`. Run A (8 epochs) decoded all `O` and obtained
neural `text_score=0.0`. Run B (24 epochs) obtained neural
`text_score=0.133333` and was retained as the final neural checkpoint. No
official `input.zip` text or prediction was used to select between the runs.

The retained checkpoint was then compared with the unchanged US-005 rule
extractor and their explicit hybrid on the same internal dev split:

| Mode | Official simulator `text_score` | Decision |
| --- | ---: | --- |
| `rule` | 1.000000 | selected shipped extraction path |
| `neural` | 0.133333 | retained for ablation; underperformed rule |
| `rule_neural_hybrid` | 0.818182 | retained as an optional local mode |

The result follows the non-force-adoption rule: strict neural was not selected,
and hybrid was not promoted because it remained below rule. The dev slice is
small and synthetic, so this comparison is implementation evidence rather than
an estimate of official competition quality.

Separately, strict neural CUDA inference processed the 100 unlabeled files in
repo-local `input.zip` with 100 successes, 0 failures, crash rate `0`, and a
validated temporary output package. This was a format/crash audit only; no
official input was labeled, scored, or used for training/tuning. This recorded
evidence does not by itself claim completion of the full verification bundle.

## Recorded US-015 Candidate Retrieval Ablation

US-015 compared alias-only, strict embedding-only, and alias+embedding on the
same internal seed/dev records with the official simulator's
`candidates_score`. A dev-only embedding threshold sweep selected `0.7` for
ICD-10 (`0.8` remained selected for RxNorm). Every final candidate set had
Jaccard `1.0`, and every final retrieval pool contained its gold code:

| Method | Overall `candidates_score` | ICD-10 | RxNorm | Candidate-set Jaccard ICD/Rx | Pool recall ICD/Rx |
| --- | ---: | ---: | ---: | ---: | ---: |
| alias | 1.000000 | 1.000000 | 1.000000 | 1.0 / 1.0 | 1.0 / 1.0 |
| embedding | 1.000000 | 1.000000 | 1.000000 | 1.0 / 1.0 | 1.0 / 1.0 |
| combined | 1.000000 | 1.000000 | 1.000000 | 1.0 / 1.0 | 1.0 / 1.0 |

Alias remains selected for both entity types because neither more complex arm
improves the official component. The fixture is intentionally small, so
embedding/combined remain available as local ablation modes for future broader
licensed terminology and dev data rather than being removed or force-adopted.

## Recorded US-017 Cross-Encoder Reranking Baseline

The US-017 model reranks only the fixed combined US-015 pool. It cannot create
a code outside that pool. Training used 33 seed+silver pairs (7 positive, 26
hard negative); the 11 dev pairs were excluded from optimizer input. The
current terminology schema has no clinical-description field, so pair
formatting uses preferred name, synonyms, aliases, and a truthful
`short_description` identifier summary derived only from preferred name,
terminology, and code. It does not invent a medical definition.

On dev, the official candidate component and secondary ranking diagnostics
were:

| Method/type | `candidates_score` | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| alias / ICD-10 | 1.000000 | 0.666667 | 1.0 | 1.0 | 1.0 | 1.0 |
| combined / ICD-10 | 1.000000 | 0.666667 | 1.0 | 1.0 | 1.0 | 1.0 |
| cross-encoder / ICD-10 | 0.666667 | 0.333333 | 1.0 | 1.0 | 0.75 | 0.815465 |
| US-014 4B LLM / ICD-10 | 1.000000 | 0.666667 | 1.0 | 1.0 | 1.0 | 1.0 |
| alias / RxNorm | 1.000000 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| combined / RxNorm | 1.000000 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| cross-encoder / RxNorm | 0.333333 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| US-014 4B LLM / RxNorm | 1.000000 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Overall `candidates_score` was alias `1.0`, combined `1.0`, and
cross-encoder `0.833333`. Alias remains selected for both types: the
cross-encoder underperformed on both ICD-10 and RxNorm. The
cross-encoder remains available for local ablation. The later US-014 fixed-pool
run used the same combined-pool fingerprint for both neural rerankers. The LLM
scored `1.0`, but only tied alias while its final rerun P50/P95 latency was
`1007.086/1285.207` ms, versus `57.990/103.565` ms for the cross-encoder.
Alias therefore remains selected; the LLM and cross-encoder are retained as
lab ablations. Threshold calibration and reported internal quality use dev
because this fixture has no separate reranker validation split.

## US-014 LLM Evaluation Contract

US-014 compares the rule assertion baseline, the pinned 4B non-thinking LLM,
the pinned 8B non-thinking quality ceiling, and the initial confidence-gated
4B fallback on the same document-level dev split. It reports micro/macro and
per-label F1, full three-flag exact match, and the official simulator
`assertions_score`. The LLM diagnostics additionally report fallback
invocation rate, strict JSON/schema validity, exact batch-ID-integrity failure
rate, input/generated token counts, batch-call latency, and OOM occurrences.

The reranking comparison materializes one deterministic combined US-015 pool
snapshot and gives that identical pool to the 4B LLM and US-017 cross-encoder.
The LLM sees opaque candidate IDs only. Reported metrics include the official
`candidates_score`, Recall@1/3/5, MRR@5, and NDCG@5 separately for ICD-10 and
RxNorm. Invalid LLM output is measured as invalid; fallback or alias output
must not be reported as strict LLM quality.

The executed dev assertion benchmark was:

| Arm | `assertions_score` | Eligible score | Exact match | Micro F1 | Invocation rate |
|---|---:|---:|---:|---:|---:|
| rule | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000000 |
| 4B LLM | 0.944444 | 0.833333 | 0.666667 | 0.800000 | 1.000000 |
| 4B gated | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.333333 |
| 8B LLM | 0.944444 | 0.833333 | 0.666667 | 0.800000 | 1.000000 |
| 8B gated | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.333333 |

All observed LLM assertion responses were strict JSON/schema valid and had
zero batch-ID-integrity failures. Pure 4B and 8B quality was identical. The 4B
arm had lower load latency (`72,564` vs `198,944` ms) and roughly half peak
VRAM, so the ceiling was not adopted. On the broader seed+dev diagnostic, pure
4B scored `0.961538`; gating preserved `1.0` while invoking the model for only
1 of 7 eligible entities (`0.142857`). Rule remains the production assertion
path and gated LLM remains lab-only.

The complete per-label/runtime tables and final decisions are recorded in the
US-014 story evidence JSON. The internal fixture is small implementation
evidence, not an estimate of official competition quality. `input.zip` is
forbidden for prompt, threshold, model, or production-path selection and may
only be used for an unlabeled crash/format smoke test.

## Recorded US-016 Pareto Selection

US-016 synthesizes the executed US-013/014/015/017 component results on the
internal dev fixture and selects one architecture together with its calibrated
thresholds. Configuration A (rule extraction, rule assertions, alias linking)
scored `1.000000/1.000000/1.000000`, for `final_score=1.000000`.
Configuration B (rule, gated 4B at confidence `0.8`, alias) tied those scores
but added model latency, VRAM, and a strict-output failure surface.
Configuration C (rule, broad pure 4B assertions, fixed-pool 4B LLM reranking)
scored `1.000000/0.944444/1.000000`, for `final_score=0.983333`.
Configuration A is therefore selected by equal-or-better quality and the
lightest-runtime tie-break.

The single versioned production source is
`configs/tuning/selected_thresholds.json`. It also retains inactive neural,
embedding, LLM, and cross-encoder thresholds so ablations remain reproducible
without changing the selected runtime path. Component latency measurements
have different scopes and must remain separate; they must not be added to
invent a full-pipeline P50/P95.

The frozen US-018 stress results remain diagnostic-only and were not used to
tune or select this config. In particular, rule extraction's stress
`text_score=0.537548` is a high-priority generalization risk, not a signal to
fit thresholds to those ten notes. `input.zip` text, labels, annotations, and
predictions remain forbidden for production-path selection.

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

## Recorded Private-Like Stress Evaluation

US-018 freezes ten independently authored 1,016--1,195 character notes before
model execution. Component-isolated assertion and candidate arms use gold spans
while removing gold assertions and candidates from predictor input; named
end-to-end arms use actual extraction output and change one component from the
rule/rule/alias baseline. Missing artifacts are skips with null metrics. Started
runtime, schema, identifier, and pool failures remain failures or invalid
completed arms and never inherit fallback quality.

The RTX 3090 Ti run produced these primary diagnostics:

| Component arm | Primary metric | Result |
| --- | ---: | --- |
| rule extraction | `text_score` 0.537548 | best extraction arm, still brittle |
| neural extraction | `text_score` 0.183594 | degraded rule |
| rule-neural hybrid | `text_score` 0.398056 | degraded rule |
| rule assertions on gold spans | official `assertions_score` 0.850000; eligible diagnostic 0.750000 | historical F1 0.0 |
| pure 4B LLM assertions | official `assertions_score` 0.914286; eligible diagnostic 0.857143 | improved rule; all 10 responses valid |
| gated 4B LLM assertions | no quality metric | strict JSON failure after arm start |
| alias / embedding / combined | `candidates_score` 1.000000 | tied |
| cross-encoder | `candidates_score` 0.240196 | degraded alias |
| 4B LLM rerank | `candidates_score` 0.602941 | invalid on 3/10 documents; acceptance failed |

The rule/rule/alias end-to-end baseline scored `0.533887`; embedding and
combined tied it, cross-encoder fell to `0.427084`, neural extraction fell to
`0.186802`, and hybrid extraction fell to `0.403086`. Invalid end-to-end LLM
responses were scored with empty document candidate output or null strict-arm
quality, not with rule/alias substitutions.

This diagnostic set demonstrates fixture bias and brittleness, especially for
lab-result and symptom extraction. It does not select a new default: rule,
rule, and alias remain active until broader independent data validates a
change. US-016 owns assertion calibration, and US-013 should be revisited with
new document-disjoint long-note/raw-offset data. The stress set itself is
forbidden for that training or tuning.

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

## Recorded US-012 Final Freeze

The final Configuration A run processed the exact numbered 100-file organizer
archive with 100 successes, zero fallbacks, crash rate `0.0`, and strict
package/offset validation. The local archive SHA-256 is
`d857e4dccfd0196a8e5f19805f17633d5eea6ee076235a2a7d4409d201a34526`;
a clean rerun from the immutable source commit reproduced the ZIP bytes and the
canonical per-file entity digest exactly. This is operational/package evidence
only: the organizer inputs have no labels and were not scored, annotated,
tuned, or used to select Configuration A.

## Manual Review

Manual spot checks are valid evidence when labels are missing, but they must
record:

- sample count
- selection method
- fields reviewed
- observed failure modes
- whether evidence is gold, silver, or exploratory
- whether any official test examples were only used for crash/format audit
