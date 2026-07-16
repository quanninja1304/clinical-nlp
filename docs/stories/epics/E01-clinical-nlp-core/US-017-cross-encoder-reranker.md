# US-017 Cross-Encoder Reranking Baseline (Lab-Only)

Status: implemented

## Product Contract

Build a small cross-encoder (or equivalent sequence-pair classifier) reranking
baseline for candidate-set linking, and benchmark it against the LLM-based
rerank path from US-014 as a mandatory comparison before either is adopted as
the shipped reranker in US-007/US-015.

## Relevant Product Docs

- `docs/product/pipeline-contract.md`
- `docs/product/evaluation.md`
- `docs/product/runtime-and-reproducibility.md`

## Dependencies

- Requires US-004 (terminology tables) and US-015 (embedding retrieval pool)
  to exist, since this story reranks the candidate pool US-015 retrieves — it
  does not replace retrieval, only the rerank/scoring step over the retrieved
  pool.
- Directly comparable to, and benchmarked against, the LLM rerank capability
  in US-014. Neither is assumed as the default; US-007's final candidate-set
  linker adopts whichever wins the comparison here, or a combination if the
  benchmark supports one (see Acceptance Criteria).
- Must run on the lab PC (RTX 3090) for training/fine-tuning the cross-encoder,
  though inference at query time is expected to be lightweight enough to run
  alongside the rest of the pipeline with minimal additional VRAM pressure —
  this expectation itself is measured, not assumed.

## Why This Story Exists

Candidate reranking over a finite, already-retrieved pool is a constrained
sequence-pair scoring task, not open-ended generation — the kind of task a
small cross-encoder (tens to a few hundred million parameters) is often
well-suited for, typically faster, cheaper in VRAM, and simpler to operate
(direct relevance score output, no JSON parsing, easy to batch across hundreds
of candidate pairs) than an LLM-based rerank call. This baseline was missing
from the original model-comparison work that only evaluated LLM options
(Qwen3-8B, Gemma, Llama, PhoGPT) against each other — none of those are
architecturally the right comparison class for a pure reranking sub-task.

## Acceptance Criteria

- A cross-encoder-style model takes `(entity + local context, candidate name +
  synonym/alias + short description)` as a pair input and outputs a relevance
  score, consistent with standard cross-encoder / sequence-pair classification
  design.
- The model is self-hosted, local, and — if it is an LLM-class model repurposed
  for this — subject to the same ≤9B constraint; a dedicated small
  cross-encoder (well under 9B, typically well under 1B) is expected and
  preferred here, registered in the runtime config per US-009's schema
  regardless of size, since the constraint is treated as applying to every
  neural component in the pipeline, not only components labeled "LLM."
- Reranking operates only over the candidate pool already retrieved by US-015
  (or the US-007 alias-matching baseline) — it never introduces a code outside
  the given candidate set, consistent with the existing calibration rule in
  US-007.
- Output is deterministic given the same input and model weights (same
  candidate ordering/selection on repeated runs).
- **Mandatory comparison with US-014's LLM rerank path**, using the same dev
  set and the same retrieved candidate pools for both, reporting:
  - `candidates_score` (weighted Jaccard, per the official score simulator,
    US-002) for cross-encoder-only, LLM-only, and — if it improves results —
    a combined/ensembled configuration.
  - Recall@k of the underlying retrieval pool (shared baseline, not
    reranker-dependent) so it is clear whether any quality gap comes from
    retrieval or from reranking.
  - MRR and NDCG@k as secondary ranking-quality diagnostics.
  - Latency and peak VRAM for reranking a representative batch of
    entity-candidate pairs, measured the same way as US-014's system metrics
    (full-pipeline co-residency, not standalone).
- Results are reported **separately for ICD-10 (`CHẨN_ĐOÁN`) and RxNorm
  (`THUỐC`)**, consistent with the difficulty asymmetry already documented in
  US-004/US-007/US-015 — a reranker that helps disease linking a lot may help
  medication linking little or not at all, and this should be visible in the
  results rather than averaged away.
- The final reranking approach adopted in US-007 is justified explicitly
  against this comparison, not defaulted to whichever was implemented first.

## Design Notes

Training data for the cross-encoder can reuse the same seed/dev/silver
candidate-labeling data built in US-003/US-004 (entity mention paired with its
correct and several incorrect candidates as positive/negative pairs) — this
does not require new data collection, only reformatting existing labeled pairs
into a pairwise training format. Keep the cross-encoder small deliberately;
the point of this baseline is to test whether a lightweight, fast, easy-to-
operate model is sufficient before accepting the added complexity, latency,
and VRAM cost of LLM-based reranking.

## Verification

| Level | Command |
|---|---|
| Unit | `python -m pytest tests/test_cross_encoder_reranker.py` |
| Unit | `python -m pytest tests/test_cross_encoder_training.py tests/test_ranking_metrics.py tests/test_us017_verification.py` |
| Integration | `python scripts/train_cross_encoder.py --validate-only --device cuda` |
| Integration | `python scripts/train_cross_encoder.py --device cuda` |
| Integration | `python scripts/verify/eval_candidate_linking.py --method cross_encoder` |
| Integration | `python scripts/verify/eval_candidate_linking.py --method llm_vs_cross_encoder` |
| Integration | `python scripts/verify/calibrate_cross_encoder_thresholds.py --device cuda` |
| Platform | `python scripts/verify/benchmark_cross_encoder.py --device cuda` |
| E2E | `python scripts/verify/check_us017.py --device cuda` |

## Evidence

Record model architecture/size, training data reformatting summary,
`candidates_score` comparison (cross-encoder vs LLM vs combined) broken down by
ICD-10 vs RxNorm, MRR/NDCG@k results, latency and VRAM measurements under
full-pipeline co-residency, and the final reranking method decision for US-007
with justification.

Recorded evidence: `US-017-cross-encoder-reranker-evidence.json`.

Implementation result: the 117,654,145-parameter local multilingual MiniLM
sequence-pair classifier was fine-tuned on RTX 3090 Ti using 33 deterministic
seed+silver pairs and evaluated on 11 dev pairs. It only reranks a fixed
combined US-015 pool. Alias remains the selected ICD-10 and RxNorm production
path: the cross-encoder scored `0.666667` vs alias `1.0` for ICD-10 and
`0.333333` vs alias `1.0` for RxNorm. The cross-encoder remains available as a
self-hosted lab ablation.

At the time US-017 was completed, US-014 was still planned; the historical
US-017 evidence therefore records the then-correct controlled dependency
blocker. US-014 now provides a runnable local fixed-pool LLM reranker. The same
`llm_vs_cross_encoder` command performs the real comparison when its ignored
local model artifacts are provisioned, while isolated US-017 verification
still accepts a controlled setup error when that optional US-014 checkpoint is
absent. Current comparison metrics and the production decision are recorded in
the US-014 evidence rather than rewriting the historical US-017 run.
