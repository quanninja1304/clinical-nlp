# US-016 Threshold Tuning And Pareto Configuration Selection (Lab-Only)

Status: implemented and verified

## Product Contract

US-016 reuses the official-score simulator and the already executed US-013,
US-014, US-015, US-017, and US-018 evaluations to select one reproducible
production pipeline. It does not train or fine-tune another model. Thresholds
are selected on the internal dev split only; the frozen private-like stress
set is diagnostic evidence and the organizer `input.zip` is never a tuning or
selection surface.

The single canonical production source is
`configs/tuning/selected_thresholds.json`, upgraded to
`clinical-nlp-production-config-v1`. US-008 batch inference reads it through
the strict production-config loader. US-012's final-freeze implementation is
not yet present, but the canonical loader and config are ready for that story
to consume without copying component choices or thresholds.

## Dependencies And Evidence Sources

- US-002 official score simulator and US-010 dev-only threshold process.
- US-013 rule/neural/hybrid extraction ablation.
- US-014 local 4B/8B assertion and fixed-pool LLM reranking benchmark.
- US-015 alias/embedding/combined candidate benchmark.
- US-017 fixed-pool cross-encoder benchmark.
- US-018 frozen private-like stress evidence, fingerprint
  `1cadd17de8b760626e1073fe8f0a0974aea782c10f35ae6f729ba74394eade31`.

All score-selection inputs are internal development fixtures. The ten-note,
70-entity stress corpus was frozen before execution and is reported only as a
risk diagnostic. No label, annotation, prediction, or text from `input.zip`
was used to tune a threshold or select Configuration A, B, or C.

## Component Evidence And Threshold Selection

| Component | Evidence-set official score | Selection |
| --- | ---: | --- |
| US-013 rule / neural / hybrid extraction | `1.000000` / `0.133333` / `0.818182` `text_score` | rule |
| US-014 rule / pure 4B / gated 4B assertions | `1.000000` / `0.944444` / `1.000000` `assertions_score` | rule; gated 4B retained as a lab arm |
| US-015 alias / embedding / combined (seed + dev ablation) | `1.000000` / `1.000000` / `1.000000` `candidates_score` | ablation context only; alias by equal-quality/lightest tie-break |
| US-017 alias / combined / cross-encoder | `1.000000` / `1.000000` / `0.833333` `candidates_score` | alias |
| US-014 alias / 4B LLM fixed-pool rerank | `1.000000` / `1.000000` `candidates_score` | alias by equal-quality/lightest tie-break |

US-015's method comparison covered six seed-plus-dev documents. Its persisted
embedding thresholds, unlike that broader ablation summary, were calibrated on
the internal dev split only. Neither result uses public labels, and the
seed-plus-dev row is context rather than an A/B/C selection input.

The selected and retained ablation values are versioned together:

| Surface | Selected value | Scope and rationale |
| --- | --- | --- |
| Extraction | `method=rule` | The runtime now supports five independently applied per-type neural cutoffs before overlap merge, but the tiny dev fixture does not justify post-hoc type-specific calibration. All five retained neural-ablation thresholds remain the pre-existing permissive `0.0` and are inactive under the selected rule method. |
| Assertion | `method=rule` | The retained lab-only gated-4B threshold is `0.8`; it is inactive in production. Dev strict JSON and ID integrity were valid, but a started gated arm failed strict JSON on frozen stress evidence. |
| ICD-10 candidates | alias, score threshold `0.5`, maximum `5` | Preserves the US-010/US-015 calibrated set. Embedding threshold `0.7` and cross-encoder threshold `0.55` remain inactive ablation metadata. |
| RxNorm candidates | alias, score threshold `0.8`, maximum `3` | Preserves the asymmetric US-010/US-015 calibration. Embedding threshold `0.8` and cross-encoder threshold `0.5` remain inactive ablation metadata. |
| Retrieval pool | per-type retrieval threshold `0.25`, embedding top-k `20` | Used only by inactive embedding/combined/reranker arms; ICD-10 and RxNorm remain separate. |

Worse sweep arms remain evidence instead of being discarded. In particular,
the cross-encoder's tuned thresholds did not make it competitive with alias,
and no unsupported LLM selection threshold is invented for the strict
fixed-pool reranker.

## Pareto Configuration Comparison

The dev scores below are a declared synthesis of already executed component
runs on the same internal dev fixture. A and B have the same selected rule
extraction and alias candidate path; C combines the executed pure-4B assertion
and fixed-pool 4B reranking arms. This is not presented as a new full-batch
latency benchmark.

| Configuration | Extraction / assertions / candidates | `text_score` | `assertions_score` | `candidates_score` | `final_score` | Runtime and validity evidence | Risk / decision |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| A — lightest | rule / rule / alias | `1.000000` | `1.000000` | `1.000000` | `1.000000` | CPU-capable deterministic path; no neural-model JSON or ID-integrity surface; no common-scope 100-file P50/P95 was measured for this comparison | low; selected |
| B — balanced | rule / gated 4B at `0.8` / alias | `1.000000` | `1.000000` | `1.000000` | `1.000000` | Dev gated assertion-call P50/P95 `369.584/369.584` ms, strict JSON validity `1.0`, zero ID-integrity failures; about `8.10` GB assertion-run peak allocation and `10,102` MiB in the broader 4B co-residency run | medium; rejected because it adds latency/VRAM and a stress strict-JSON failure without dev gain |
| C — quality-priority | rule / broad pure 4B / 4B fixed-pool LLM rerank | `1.000000` | `0.944444` | `1.000000` | `0.983333` | Pure-assertion P50/P95 `371.688/3078.374` ms; rerank P50/P95 `1007.086/1285.207` ms; dev strict outputs valid. These component latencies have different scopes and are not added. The broader co-residency evidence peaked at `10,102` MiB | medium-high; rejected for lower dev score, model/runtime cost, and stress rerank validity failures |

All LLM values refer to the pinned Apache-2.0 local 4B model with
`uses_external_api=false`. The 8B quality-ceiling arm produced the same dev
assertion quality as 4B while peaking near `16.46` GB, so it is not part of
the selected or balanced production candidates. Configuration A avoids model
license redistribution and artifact-provisioning risk in normal inference;
Configurations B and C require the pinned local Apache-2.0 checkpoint and
strict offline provisioning. Latency numbers retain their original
component-level scopes. No synthetic full-pipeline P50/P95 is created by
adding measurements from separate runs.

## Frozen Stress Diagnostic And Residual Risk

The frozen stress run is deliberately excluded from threshold/configuration
selection. Its results are retained as a generalization warning:

| Arm | Diagnostic result |
| --- | ---: |
| rule / neural / hybrid extraction | `0.537548` / `0.183594` / `0.398056` `text_score` |
| rule / pure 4B assertions | `0.850000` / `0.914286` official `assertions_score` |
| alias / embedding / combined candidates | all `1.000000` `candidates_score` |
| cross-encoder / 4B LLM rerank candidates | `0.240196` / `0.602941` `candidates_score` |
| rule/rule/alias end-to-end | `0.533887` `final_score` |

Strict JSON/identifier failures remain real failures, not fallback scores. The
gated assertion arm failed strict JSON after starting; LLM reranking was
invalid on 3 of 10 gold-span documents and on all 10 end-to-end documents.
Conversely, pure 4B assertion output was valid for all ten stress documents.
These mixed results are promising assertion evidence but are not permission to
retune on the stress labels.

Most importantly, rule extraction's stress `text_score=0.537548` means the
selected pipeline may be brittle on private-like longer notes, lab-result and
symptom language, and Unicode raw offsets. A document-disjoint targeted
extraction/data-generation follow-up is recommended if schedule permits. If
the deadline is constrained, Configuration A can proceed to US-012 freeze with
this risk recorded; the frozen stress corpus must not become training or
tuning data.

## Final Decision

Select **Configuration A: rule extraction, rule assertions, and alias
candidate linking**. It reaches the maximum synthesized internal-dev official
score, matches B without its LLM cost/failure surface, exceeds C, needs no GPU
or model weights for normal inference, and is the lowest license and
reproducibility risk. Neural NER, gated/pure LLM, embedding, combined,
cross-encoder, and fixed-pool LLM reranking remain explicit self-hosted lab
ablations; none is deleted or silently counted as baseline quality.

The canonical `configs/tuning/selected_thresholds.json` records the selected
architecture, thresholds, model provenance for inactive arms, local-only
runtime policy, evidence link, dev tuning split, official-test prohibition,
and diagnostic-only stress policy. A strict loader rejects malformed or
drifted production configuration before batch inference.

## Verification Commands

The exact pass/fail command log is tracked in the US-016 evidence. The verified
command bundle is:

```bash
./.conda/bin/python -m pytest tests
./.conda/bin/python scripts/verify/check_runtime_constraints.py
./.conda/bin/python scripts/verify/check_test_set_leakage.py --scope tuning
./.conda/bin/python scripts/verify/check_test_set_leakage.py --scope stress_eval
./.conda/bin/python scripts/verify/compare_pareto_configurations.py
./.conda/bin/python scripts/verify/error_analysis_report.py --pipeline final
./.conda/bin/python scripts/verify/check_reproducibility_package.py
git diff --check
```

## Evidence

Machine-readable metrics, exact source references, validation status,
commands, and the final configuration digest are recorded in
`docs/stories/epics/E01-clinical-nlp-core/US-016-threshold-pareto-evidence.json`.
Weights, checkpoints, caches, generated indexes, environments, Harness state,
`input.zip`, and output archives are runtime artifacts and are not US-016
tracked evidence.
