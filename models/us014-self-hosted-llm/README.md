# US-014 Self-Hosted LLM Runtime Artifacts

This directory is the local artifact root for the US-014 shared LLM adapter.
Only this README, `.gitignore`, and `manifest.json` are committed. Model
weights, tokenizer assets, downloader bookkeeping, quantized variants, and
inference caches are runtime artifacts denied by the directory-level
`.gitignore`.

US-014 evaluates two public, self-hosted Qwen models below the 9B competition
limit:

| Role | Model | Revision | Parameters | Local path |
|---|---|---|---:|---|
| Primary small candidate | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` | 4,022,468,096 | `models/us014-self-hosted-llm/qwen3-4b-instruct-2507` |
| Quality ceiling only | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | 8,190,735,360 | `models/us014-self-hosted-llm/qwen3-8b` |

Both upstream repositories are public, ungated, and Apache-2.0 licensed. The
4B Instruct 2507 model supports only non-thinking mode. The 8B ceiling model
supports both modes, so the adapter must call its chat template with
`enable_thinking=False`; thinking output is not permitted in the shipped
pipeline.

## One-Time Acquisition

Provision the small model into its ignored local directory, pinning the exact
revision:

```bash
./.conda/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen3-4B-Instruct-2507', revision='cdbee75f17c01a7cc42f958dc650907174af0554', local_dir='models/us014-self-hosted-llm/qwen3-4b-instruct-2507')"
```

Provision the 8B model only when running the quality-ceiling benchmark:

```bash
./.conda/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218', local_dir='models/us014-self-hosted-llm/qwen3-8b')"
```

These are setup commands and require network access once. Normal inference
loads only the recorded local path with `local_files_only=True` and should set
both `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. It never requires an
external inference API, an API credential, or a network connection. The
organizer can independently repeat either acquisition from the public model
repository and pinned revision.

The RTX 3090 Ti supports BF16 for both models. The 4B model is the preferred
runtime candidate because it leaves materially more VRAM for the existing NER,
embedding, and reranking components. The 8B model is an upper-quality baseline,
not a production default; it must use direct/low-CPU-memory CUDA loading and a
bounded prompt/output length because its BF16 weights are approximately
16.4 GB and the lab host has limited system RAM.

## Runtime Decisions

- Rule-based assertion prediction remains the default path. The LLM is invoked
  only as a measurable, confidence-gated fallback and invalid output returns
  atomically to the baseline.
- The 4B model is the smallest-model candidate. It may be selected for the
  gated fallback only if the executed assertion benchmark justifies it.
- The 8B model is benchmarked as a ceiling and is not automatically selected
  merely because it is below the 9B limit.
- LLM candidate reranking is benchmark-only. The active candidate-linking mode
  remains the existing non-LLM path unless measured evidence supports a later
  decision.
- Neither model is used for default NER extraction.
- Outputs are accepted only after strict JSON/schema and batch-id-integrity
  validation. Reasoning traces or commentary are invalid responses.

## License Compliance Checklist

The upstream model cards and license files identify both selected models as
Apache-2.0:

- 4B source: <https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507>
- 8B source: <https://huggingface.co/Qwen/Qwen3-8B>
- Use, modification, and redistribution are permitted, including commercial
  use, subject to the Apache-2.0 conditions.
- Redistribution must include the license, retain applicable copyright,
  attribution, and NOTICE material, and identify modified files as required.
- Adapter or merged derivative weights may be redistributed subject to those
  obligations; this story does not create or commit such weights.
- Apache-2.0 imposes no model-specific field-of-use or acceptable-use
  restriction, but it does not grant trademark rights.
- Both repositories are public and ungated, so independent reproduction does
  not require a Hugging Face access token.
- This source repository intentionally commits no base, quantized, adapter, or
  merged weights. Recipients provision the pinned public weights themselves
  using the commands above.
