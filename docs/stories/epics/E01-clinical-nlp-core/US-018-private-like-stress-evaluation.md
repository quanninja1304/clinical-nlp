# US-018 Private-Like Stress Evaluation

Status: implemented

## Lane

normal

## Product Contract

Create a frozen, project-internal, private-like stress set and use it to
evaluate every available extraction, assertion, and candidate-linking arm
without using official public-test labels, per-file predictions, or text for
tuning. The stress set is evaluation-only evidence: it must never become
training data or a threshold/prompt/model-selection surface.

## Relevant Product Docs

- `docs/product/data-generation.md`
- `docs/product/evaluation.md`
- `docs/product/pipeline-contract.md`
- `docs/product/runtime-and-reproducibility.md`

## Acceptance Criteria

- Tracked raw `.txt` notes and gold `.json` arrays live under
  `data/stress/private_like/`; every entity uses the five-field official schema
  and satisfies `text == raw_text[start:end]` with end-exclusive offsets.
- The deterministic set covers long 800--2500 character notes, negation hard
  cases, history, family scope, symptom-versus-diagnosis typing, lab name/result
  splitting, medication/non-medication cases, and difficult ICD-10/RxNorm
  candidate linking.
- Provenance is limited to independently authored synthetic text, committed
  seed/dev/silver pattern families, local terminology tables, and aggregate
  structure statistics already recorded for `input.zip`. No official note,
  label, or pipeline output is copied or used for tuning.
- Validation rejects offset/schema errors, duplicate record/entity keys,
  non-deterministic assertion/candidate ordering, unknown candidate codes,
  incomplete required coverage, and changes from the deterministic build.
- Extraction compares rule, strict neural, and strict rule-neural hybrid with
  `text_score`, exact entity precision/recall/F1, per-type errors, confusion,
  false positives/negatives, and raw-offset validation.
- Assertions compare rule, strict local LLM, and confidence-gated local LLM on
  frozen gold spans, reporting the official assertion component and eligible
  per-label F1/exact-match diagnostics without leaking gold assertions into
  predictor input.
- Candidate linking compares alias, strict embedding, combined, fixed-pool
  cross-encoder, and fixed-pool local-LLM reranking. It reports official
  `candidates_score`, Recall@1/3/5, MRR@5, and NDCG@5 separately for ICD-10 and
  RxNorm. Both rerankers consume one immutable combined-pool snapshot.
- Missing optional local model/index artifacts produce explicit controlled
  skips with null metrics. Model execution, fallback, schema, identifier, or
  pool-integrity failures are never relabeled as skips or baseline quality.
- The complete evaluator runs on the lab RTX 3090-class GPU and records exact
  commands, hardware, latency, peak VRAM, failures, component improvements and
  degradations, and a US-016/revisit-US-013 recommendation.
- Model weights, indexes, caches, environments, Harness state/binaries,
  `input.zip`, generated outputs, and binary artifacts remain untracked.

## Design Notes

- Freeze and validate the stress dataset before the first quality run. Do not
  recalibrate thresholds, prompts, or model weights after viewing stress
  results.
- Component-isolated assertion and candidate metrics use gold spans so an
  extraction miss does not hide the component's behavior. Named end-to-end
  arms additionally hold all non-varied components at the production rule or
  alias baseline.
- Official public input contributes aggregate length/header statistics only;
  individual text and predictions are out of scope.

## Validation

| Layer | Expected proof |
| --- | --- |
| Unit | `./.conda/bin/python -m pytest tests` |
| Integration | `./.conda/bin/python scripts/verify/build_stress_eval.py` |
| Integration | `./.conda/bin/python scripts/verify/check_stress_eval.py` |
| Integration | `./.conda/bin/python scripts/verify/check_test_set_leakage.py --scope stress_eval` |
| Platform | `./.conda/bin/python scripts/verify/eval_stress_pipeline.py --all` (final run generated the full report and exited 1 because its raw status was `failed`) |
| Runtime | `./.conda/bin/python scripts/verify/check_runtime_constraints.py` |

## Harness Delta

The existing Harness CLI and policy are sufficient. US-018 adds one normal-lane
durable story and a repository-local verification command; it does not change
Harness policy, schema, installer, or binary behavior.

## Evidence

Machine-readable evidence is recorded in
`US-018-private-like-stress-evaluation-evidence.json`. The frozen ten-note set
contains 70 entities and passed deterministic byte, schema, raw-offset,
ordering, terminology, coverage, and leakage checks with fingerprint
`1cadd17de8b760626e1073fe8f0a0974aea782c10f35ae6f729ba74394eade31`.

The final local-only RTX 3090 Ti run attempted every arm and generated its report
in 261.026 seconds with sampled peak GPU use of 10,041 MiB and zero OOMs. The
raw report status is `failed`: assertion arms contain explicit strict-JSON
failures, candidate evaluation is partial because an LLM arm completed invalid,
and end-to-end evaluation contains failed or invalid LLM arms. None was replaced
by fallback quality. Rule extraction was best among extraction arms but scored only
`0.537548`, so it appears brittle on this diagnostic set. Neural (`0.183594`)
and hybrid (`0.398056`) were worse. Alias, embedding, and combined candidate
arms tied at `1.0`; cross-encoder fell to `0.240196`, and invalid LLM rerank
documents were penalized. Pure LLM assertions improved the gold-span eligible
score from rule `0.75` to `0.857143`, but gated and end-to-end LLM assertion
arms had strict JSON failures.

These findings create US-016 and revisit-US-013 recommendations but do not
change the rule/rule/alias production defaults or permit tuning on the stress
set.
