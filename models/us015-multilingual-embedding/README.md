# US-015 Multilingual Embedding Artifact

This directory is the registered local artifact root for the US-015 ICD-10
and RxNorm retrieval indexes. Only this README, `.gitignore`, and
`manifest.json` are committed. Model weights, tokenizer files, generated
vectors, index files, caches, and build reports are runtime artifacts and are
denied by the directory-level `.gitignore`.

The selected encoder is
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` at revision
`e8f8c211226b894fcb81acc59f3b34ba3efd5f42` (Apache-2.0). A strict-offline
local load measured 117,653,760 parameters and a 384-dimensional embedding on
the lab RTX 3090 Ti. Normal index build and query paths load only the local
artifact and require no network or external API.

Provision the public model once into the ignored `model/` directory, pinning
the recorded revision. For example:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42', local_dir='models/us015-multilingual-embedding/model', allow_patterns=['config.json','config_sentence_transformers.json','model.safetensors','modules.json','sentence_bert_config.json','sentencepiece.bpe.model','special_tokens_map.json','tokenizer.json','tokenizer_config.json','unigram.json','1_Pooling/config.json','README.md'])"
```

The revision and `model.safetensors` checksum identify the executable model.
Downloader bookkeeping may change directory-level byte totals, so do not use a
whole-directory size as the model identity or determinism check.

Index schema v2 additionally fingerprints the local weight, tokenizer,
configuration, pooling, and encoding settings. Query rejects a different
encoder fingerprint, and linker setup rejects an index built from terminology
rows that no longer match the live TSV-derived index.

After provisioning, disconnect network access and build the two independent
flat cosine indexes:

```bash
python scripts/build_embedding_indexes.py \
  --model-path models/us015-multilingual-embedding/model \
  --output-dir models/us015-multilingual-embedding/indexes \
  --device cuda
```

The generated `indexes/` subtree contains separate ICD-10 and RxNorm
artifacts. It is reproducible from the tracked terminology TSV files and is
never committed. The exact-cosine flat format is intentionally honest about
the current small fixture; its public interface can later be backed by an ANN
implementation without merging the two terminology namespaces.
