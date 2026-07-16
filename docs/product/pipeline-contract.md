# Pipeline Contract

## Canonical Flow

```text
raw .txt clinical note
  -> schema/input validation
  -> offset-preserving internal normalization
  -> selectable entity extraction and type classification (rule, neural, hybrid)
  -> assertion prediction
  -> candidate-set linking for diagnosis/medication entities
  -> per-file JSON validation
  -> output/1.json ... output/100.json
  -> output.zip validation
```

Relation extraction, knowledge graph loading, and analytics are not part of the
core flow for Round 1.

## Canonical Production Configuration

`configs/tuning/selected_thresholds.json` is the only versioned production
source for component selection and thresholds. The strict runtime loader must
reject schema or metadata drift and construct the US-008 batch pipeline from
that file. The US-016 selection is Configuration A: `rule` extraction,
`rule` assertions, and `alias` candidate linking, with ICD-10 threshold/max
`0.5/5` and RxNorm threshold/max `0.8/3`.

Neural extraction, gated/pure local LLM assertions, embedding/combined
retrieval, cross-encoder reranking, and fixed-pool LLM reranking remain
explicit lab arms and fallbacks where their contracts say so; their presence
must not change the production path or let fallback quality be attributed to
an ablation. The completed US-012 freeze reads this same canonical config
through the strict loader; it does not copy component choices into another
production file.

## Entity Object Schema

Each predicted entity is represented as one object:

```json
{
  "text": "cụm từ trong input",
  "position": [0, 0],
  "type": "TRIỆU_CHỨNG",
  "assertions": [],
  "candidates": []
}
```

All five fields must be present for every entity. Use `[]` instead of omitting a
field when assertions or candidates do not apply.

The schema is inferred from the official task statement and examples. If the
organizer later publishes a stricter validator or sample JSON, that source
supersedes this inferred contract.

## Official Entity Types

The `type` field must be exactly one of:

- `TRIỆU_CHỨNG`
- `TÊN_XÉT_NGHIỆM`
- `KẾT_QUẢ_XÉT_NGHIỆM`
- `CHẨN_ĐOÁN`
- `THUỐC`

Wrong type assignment is treated as a severe error: even if the text span is
right, the prediction behaves like both a false positive and a missed gold
entity for scoring purposes.

## Offset Rules

- `position` is `[start, end]` in character offsets of the original `.txt`
  file.
- `end` is exclusive, matching Python slicing.
- `text == raw_text[start:end]` must hold for the original unmodified file
  content.
- Any normalization, abbreviation expansion, whitespace cleanup, or tokenization
  is internal only and must preserve a mapping back to original raw-text
  offsets.
- Output spans must never be reported against normalized text if normalization
  changes string length or character positions.

Neural tokenization must use fast-tokenizer offset mappings into the original
raw string. Sliding windows may overlap, but decoded/deduplicated entities must
still satisfy `text == raw_text[start:end]`. Strict neural evaluation must not
silently substitute rule predictions; only the explicit optional hybrid mode
may use the documented rule fallback.

## Assertions

`assertions` is a multi-label set chosen from:

- `isNegated`
- `isFamily`
- `isHistorical`

The field should be non-empty only for:

- `TRIỆU_CHỨNG`
- `CHẨN_ĐOÁN`
- `THUỐC`

For `TÊN_XÉT_NGHIỆM` and `KẾT_QUẢ_XÉT_NGHIỆM`, return `[]`. When multiple
assertions apply, use deterministic order: `isNegated`, `isFamily`,
`isHistorical`.

Assertion prediction exposes three explicit local modes: `rule`, strict `llm`,
and `gated_llm`. `rule` remains the production default. Strict LLM evaluation
must exercise the selected local model rather than silently counting fallback
quality as model quality. In normal batch inference, `gated_llm` sends all
eligible low-confidence entities from one document in one request. The full
generated response is accepted only when it is a strict JSON object with
exactly the requested entity IDs and boolean values for all three assertion
flags. Missing/extra/malformed IDs, invalid JSON/schema, model unavailability,
or generation failure rejects the entire document response and preserves the
rule assertions. No partial LLM result may leak into output.

## Candidate Mapping

`candidates` is a list of codes:

- `CHẨN_ĐOÁN` -> ICD-10
- `THUỐC` -> RxNorm
- all other types -> `[]`

The score uses Jaccard similarity over the candidate set, so the linker should
optimize a calibrated candidate set rather than only top-1 accuracy or an
unbounded high-recall list.

Candidate order does not change set-based scoring, but outputs must remain
deterministic. Sort by descending score and break ties by code.

Candidate linking supports four explicit local arms: `alias`, `embedding`,
`combined`, and `cross_encoder`. The deterministic US-007 alias/string matcher
remains the production default and fallback. US-015 embedding retrieval uses
separate ICD-10 and RxNorm indexes and feeds the same per-type thresholds and
maximum candidate counts; `combined` unions both pools before the same
deterministic selection. US-017 `cross_encoder` only scores and reranks the
fixed `combined` pool: it must never introduce a code outside that pool, sorts
equal scores by code, and remains an opt-in lab/ablation arm.

US-014 additionally provides an LLM fixed-pool reranking benchmark. The model
receives opaque candidate IDs for the same materialized combined pool used by
the cross-encoder comparison. It must return every supplied candidate ID
exactly once, may select only a duplicate-free subset of those IDs, and cannot
emit a terminology code directly. Any missing, extra, duplicate, or invented
ID invalidates the whole document response. This arm is not a production
default or an ensemble; alias remains active unless later measured evidence
justifies a separate decision.

Missing or invalid local neural artifacts must not crash batch inference. A
cross-encoder batch failure falls back atomically to alias linking for the
whole document so one output never mixes partially reranked and fallback
entities. Strict embedding/cross-encoder evaluation must surface any fallback
as an error instead of silently attributing alias behavior to a neural arm.

## Batch Submission Contract

Official test input shape:

```text
test/
`-- input/
    |-- 1.txt
    |-- 2.txt
    `-- ...
```

Submission archive shape:

```text
output.zip
`-- output/
    |-- 1.json
    |-- 2.json
    `-- ...
```

The batch runner must create exactly one JSON file for each input file and must
not crash the full batch because of an empty, unusually long, or entity-free
note.

The US-012 production gate additionally requires the exact numbered set
`1..100`, zero per-file fallbacks, and a byte-reproducible archive. ZIP entry
timestamps, permissions, compression settings, and numeric order are fixed so
a clean rerun can compare the complete archive SHA-256 rather than only an
unordered entity set.
