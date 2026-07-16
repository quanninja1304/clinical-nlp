# 0012 Select US-016 Production Configuration

Date: 2026-07-16

## Status

Accepted

## Context

US-013, US-014, US-015, and US-017 introduced self-hosted neural extraction,
LLM assertion/reranking, embedding retrieval, and cross-encoder reranking lab
arms. Their internal-dev evidence does not show a production-quality gain over
the established rule/rule/alias path: rule extraction scores `1.000000` versus
neural `0.133333` and hybrid `0.818182`; alias, embedding, combined, and 4B
LLM reranking tie at candidate score `1.000000`; the cross-encoder scores
`0.833333`; and pure 4B assertions score `0.944444` versus rule and gated 4B at
`1.000000`.

The frozen US-018 stress corpus exposes generalization risk but, by ADR 0011,
cannot select or tune a configuration. Rule extraction scores only `0.537548`
there. Gated assertions have a strict JSON failure, while LLM reranking has
identifier/strict-output failures and scores below alias. These are real
diagnostics, not fallback quality and not permission to fit the ten notes.

The project also needs one production source that US-008 batch inference and
the future US-012 freeze can consume without architecture choices or
thresholds drifting across CLI and code defaults.

## Decision

- Select US-016 Configuration A: rule extraction, rule assertions, and alias
  candidate linking.
- Use `configs/tuning/selected_thresholds.json`, upgraded to
  `clinical-nlp-production-config-v1`, as the sole versioned production
  configuration. US-008 reads it through the strict loader; US-012 must use
  the same loader when its final-freeze implementation is added.
- Keep the inactive lab settings in that config for reproducibility: neural
  confidence `0.0` for each recorded type, gated-4B assertion confidence
  `0.8`, ICD-10 alias threshold/max `0.5/5`, RxNorm alias threshold/max
  `0.8/3`, embedding thresholds `0.7/0.8`, and cross-encoder thresholds
  `0.55/0.5`.
- Retain Configuration B (rule/gated 4B/alias) and Configuration C
  (rule/broad pure 4B/fixed-pool 4B LLM rerank) as self-hosted lab ablations.
  Neither is a production fallback that may be credited with baseline quality.
- Base selection only on the internal dev evidence. `input.zip` is forbidden
  for tuning/configuration selection, and the frozen stress set remains
  diagnostic-only.
- Preserve latency and VRAM evidence at its measured component/run scope. Do
  not add separately measured assertion and reranking latency to manufacture a
  full-pipeline P50/P95.

Configuration A has synthesized dev component scores
`1.000000/1.000000/1.000000` and `final_score=1.000000`. Configuration B ties
that score but adds 4B latency, roughly 8.10 GB assertion-run allocation,
model provisioning, and a strict-output failure surface. Configuration C has
`1.000000/0.944444/1.000000` and `final_score=0.983333`, while adding both LLM
assertion and reranking costs. A therefore dominates or ties on measured dev
quality and is strictly lighter operationally.

## Alternatives Considered

1. Promote gated 4B assertions as the balanced default. Rejected because it
   ties rule on dev, adds latency/VRAM/license-provisioning cost, and its
   started frozen-stress arm failed strict JSON validation.
2. Promote broad 4B assertion plus LLM fixed-pool reranking. Rejected because
   it lowers synthesized dev `final_score`, only ties alias candidates on dev,
   and has strict reranking failures on frozen stress evidence.
3. Promote embedding/combined or cross-encoder candidate linking. Rejected
   because embedding/combined only tie alias and the cross-encoder degrades
   candidate quality on both dev and stress.
4. Promote neural or hybrid extraction. Rejected because both trail rule on
   internal dev and on frozen stress diagnostics.
5. Create a second final-pipeline config. Rejected because it would duplicate
   the existing US-010 threshold source and create drift risk.
6. Select a new configuration from the frozen stress scores. Rejected because
   that violates the predeclared diagnostic-only boundary.

## Consequences

Positive:

- Normal production inference is deterministic and needs no GPU, model
  weights, network, external API, or credential.
- One strict, versioned source controls both component choices and calibrated
  thresholds.
- More complex self-hosted arms remain reproducible for future evaluation
  without being force-adopted or deleted.

Tradeoffs:

- The selected extraction path remains brittle on private-like long notes;
  stress `text_score=0.537548` is an explicit high-priority risk.
- Small synthetic dev data cannot estimate public-test quality.
- US-012 still needs its freeze implementation and must adopt the canonical
  loader before this can be considered a final competition freeze.

## Follow-Up

- Create document-disjoint targeted extraction data/improvement work for long
  notes, lab-result and symptom language, and Unicode raw offsets. Do not train
  or tune on `input.zip` or the frozen US-018 corpus.
- If the deadline is constrained, proceed to US-012 with Configuration A and
  the extraction risk recorded; otherwise complete the targeted extraction
  follow-up before freeze.
- Reconsider gated LLM assertions only after strict JSON and ID integrity pass
  on new independent validation data with a measurable end-to-end gain.
