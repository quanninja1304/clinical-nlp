# US-013 Neural NER Local Artifact

This directory is the registered local artifact root for the US-013 neural
named-entity recognizer. The committed files describe how to reproduce the
artifact; trained weights, optimizer state, checkpoints, tokenizer caches, and
other generated binaries are intentionally ignored and must not be committed.

The selected architecture is a multilingual DistilBERT token classifier for
the five official entity types, initialized from
`distilbert-base-multilingual-cased`. Its fast tokenizer exposes offset
mappings needed to project token predictions back to exact raw-text character
spans. The trained classifier has 134,742,539 measured parameters, well below
the 9B hard ceiling. Training and parameter-count evidence are produced locally
on the lab RTX 3090-class GPU.

Normal inference is local-only: load the selected checkpoint from this
directory, require no API credentials, and disable model-hub/network fallback.
If weights are absent, the optional hybrid extractor retains the rule-based
extractor as its documented fallback and ablation baseline.

Expected generated layout (untracked):

```text
models/us013-neural-ner/
|-- checkpoint-final/
|   |-- config.json
|   |-- model.safetensors
|   `-- tokenizer files
`-- checkpoints/
```

See `manifest.json` for the source model, data inputs, runtime declarations,
and expected training/evaluation commands.
