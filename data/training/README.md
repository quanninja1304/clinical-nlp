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
  `D:/REsearch/vtar/input.zip::input/*.txt` and stores aggregate structure
  findings only: 100 public unlabeled files under `input/`, 98/100 with
  numbered section headers, and character lengths ranging 136-4428.

Official test files must not be used as labels or tuning data. If official test
paths are ever referenced for unlabeled audit or packaging, add explicit
allowlist metadata in `manifest.json` with a reason and scope.
