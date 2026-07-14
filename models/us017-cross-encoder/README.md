# US-017 Cross-Encoder Runtime Artifacts

This directory is the local artifact root for the US-017 multilingual
sequence-pair reranker. Generated checkpoints, tokenizer files, training
reports, and caches are intentionally ignored and must not be committed.

The committed `manifest.json` records provenance and the expected runtime
layout without including model weights. Recreate the local checkpoint with:

```bash
./.conda/bin/python scripts/train_cross_encoder.py --device cuda
```

Normal inference loads `checkpoint-final/` with `local_files_only=True` and
does not use an external API or network connection.
