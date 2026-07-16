# 0010 Keep Rule And Alias Defaults After LLM Benchmark

Date: 2026-07-14

## Status

Accepted

## Context

US-014 introduced a local, non-thinking LLM adapter for assertion fallback and
fixed-pool candidate reranking. The internal dev fixture is deliberately small:
it has three assertion-eligible entities and only two documents that invoke the
candidate reranker. These runs can verify integration, strict JSON and ID
contracts, and runtime feasibility, but they are not sufficient evidence for a
complex production-policy change.

The rule assertion baseline scored `1.0`. Pure 4B and 8B assertion inference
both scored `0.944444` on the official assertion component, while their gated
forms tied rule at `1.0` by invoking the LLM for one of three eligible dev
entities. The 8B model showed no quality gain over 4B and used approximately
twice the peak VRAM: about 16.45 GB versus 8.11 GB.

For candidate reranking, the 4B LLM improved on the US-017 cross-encoder
(`candidates_score` `1.0` versus `0.833333`) but only tied the existing alias
linker at `1.0`. Its final repository-level P50/P95 latency was
`1007.086/1285.207` ms with about 9.19 GB peak VRAM, versus
`57.990/103.565` ms and about 0.99 GB for the
cross-encoder. Alias requires neither neural reranker cost.

## Decision

- Rule-based assertion prediction remains the production default.
- The gated 4B LLM remains a local fallback and ablation only. Its current
  confidence threshold is an initial heuristic; US-016 owns calibration and
  any later promotion decision.
- Alias matching remains the production candidate-linking default for ICD-10
  and RxNorm. The LLM fixed-pool reranker and US-017 cross-encoder remain
  opt-in lab ablations.
- The 8B model remains a quality ceiling only. It is not selected because it
  produced no assertion-quality gain and approximately doubled LLM peak VRAM.
- No rule/LLM, cross-encoder/LLM, or other post-hoc ensemble is selected from
  this dev fixture. The sample is too small to tune or justify one without a
  high risk of overfitting.

## Alternatives Considered

1. Promote gated 4B assertion prediction immediately. Rejected because it only
   tied a perfect rule baseline on three eligible dev entities, and its final
   threshold belongs to US-016.
2. Promote the 4B LLM candidate reranker. Rejected because it tied alias rather
   than improving it while adding much higher latency and VRAM cost.
3. Select the 8B ceiling for potentially better future quality. Rejected
   because measured quality matched 4B and runtime cost was substantially
   higher.
4. Select an ensemble from the observed errors. Rejected because the tiny dev
   set provides no independent data for ensemble design or validation.

## Consequences

Positive:

- Production keeps the fastest, simplest paths that currently score best or
  tie for best.
- The local LLM adapter, strict validators, and both benchmark models remain
  available for controlled follow-up without becoming hidden defaults.
- The decision respects the smallest-sufficient-model principle and preserves
  GPU headroom for NER, embedding, and reranking components.

Tradeoffs:

- Rule assertions and alias linking may miss expressions absent from the small
  fixture vocabulary.
- The promising LLM-over-cross-encoder reranking result is not promoted until
  it can beat alias on broader held-out data.
- A later US-016 threshold or broader benchmark may legitimately supersede this
  decision.

## Follow-Up

- US-016 should calibrate assertion confidence on broader, document-disjoint
  labeled data and report the resulting invocation/quality/cost curve.
- Revisit LLM candidate reranking only when broader terminology and held-out
  examples can show improvement over alias, not merely over another ablation.
- Require an independent validation split before proposing any ensemble.
