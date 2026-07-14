# Training Data Slice

This directory contains the minimal US-003 data slice for Vietnamese Clinical
NLP development. It is intentionally small and synthetic so the pipeline can
exercise schema validation, scoring, assertion handling, terminology-backed
candidate labels, and leakage guards before larger annotation work begins.

Splits:

- `seed`: trusted gold examples for early model behavior.
- `dev`: held-out gold examples for simulator scoring and threshold tuning.
- `silver`: weak/template-style labels for training only.
- `audit`: unlabeled exploratory text only. The current audit row points to
  repo-root `input.zip::input/*.txt` and stores aggregate structure
  findings only: 100 public unlabeled files under `input/`, 98/100 with
  numbered section headers, and character lengths ranging 136-4428. The
  archive SHA-256 is
  `46fe4a578b2c4478faa7c570b218218f539c0bbf1ea409168ae67a14ad86ca35`.

Official test files must not be used as labels or tuning data. If official test
paths are ever referenced for unlabeled audit or packaging, add explicit
allowlist metadata in `manifest.json` with a reason and scope.

## US-013 Neural NER Slice

Neural NER fine-tuning reads only the manifest-declared `seed` and `silver`
splits. `dev` remains held out for evaluation and is never included in the
optimizer input. The committed training slice has seven records and 21 entity
mentions with this class distribution:

- `TRIỆU_CHỨNG`: 6
- `TÊN_XÉT_NGHIỆM`: 4
- `KẾT_QUẢ_XÉT_NGHIỆM`: 4
- `CHẨN_ĐOÁN`: 3
- `THUỐC`: 4

The four US-013 augmentation records are project-internal synthetic numbered-
section templates. Their abbreviations, values, and surrounding text are
distinct from the dev split and from official public test notes. Each record
keeps its generation method and template family in `source` metadata. These
silver examples provide minimum class coverage; they are not gold annotations
or evidence of production-level corpus size.

Validate data readiness and leakage without loading model weights:

```bash
python scripts/train_ner.py --validate-only
```

Fine-tune `distilbert-base-multilingual-cased` on a local CUDA GPU with the
committed deterministic seed and fp16 configuration:

```bash
python scripts/train_ner.py --device cuda --fp16
```

The generated checkpoint and JSON training report are written under
`models/us013-neural-ner/checkpoint-final/`. That generated model subtree is
runtime evidence only and must not be committed. BIO labels are aligned from
the raw, end-exclusive character spans stored in each JSONL record; training
fails before model loading if any official entity type is absent.
