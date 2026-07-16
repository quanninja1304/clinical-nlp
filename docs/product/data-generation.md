# Data Generation Contract

## Goal

Create enough Vietnamese training and dev data to support extraction, typing,
assertion prediction, and candidate linking without using the official unlabeled
test files as labels or tuning data.

## Required Splits

- `seed`: high-trust manually annotated examples.
- `dev`: held-out examples used for official score simulation and threshold
  tuning.
- `silver`: weakly supervised or template-generated examples used for training.
- `audit`: optional exploratory notes used only to inspect text style and crash
  risk.

Official test files may only appear in `audit`, and only without labels or
threshold decisions.

The current organizer-provided data drop is the repo-local, Git-ignored
`input.zip` (SHA-256
`46fe4a578b2c4478faa7c570b218218f539c0bbf1ea409168ae67a14ad86ca35`),
which contains `input/1.txt` through `input/100.txt`. Treat both `input/*.txt` and
`*input.zip::input/*.txt` as official public test input paths. They are allowed
only as unlabeled audit references with explicit allowlist metadata.

The latest structure-only audit of that zip records 100 unlabeled files, 98/100
with numbered section headers, character length range 136-4428, mean 1323.4,
median 1222.5, dosage patterns in 15 files, and one observed vital-sign
shorthand case. These aggregate statistics may guide fixture shape; individual
files must not be labeled, converted into dev records, or used for threshold
tuning.

## Annotation Coverage

The seed/dev sets should cover:

- all five official entity types
- empty and non-empty `assertions`
- `isNegated`, `isFamily`, and `isHistorical`
- diagnosis entities with one and multiple ICD-10 candidates
- medication entities with RxNorm candidates
- lab-name and lab-result adjacency, for example `NEUT%: 76,4`
- lab abbreviation plus explanation/value patterns, for example
  `ast (aspartate aminotransferase) là 319`
- English generic medication names with dosage/route/frequency, for example
  `aspirin 325mg hằng ngày`
- short, long, empty, and entity-free notes

## Terminology Dependency

Gold `candidates` labels require real terminology lookup:

- diagnosis labels require at least a minimal ICD-10 table
- medication labels require at least a minimal RxNorm table

Entity span, type, and assertion annotation can start before terminology is
complete, but gold candidate labels should not be assigned until the relevant
terminology resource exists and has provenance.

## Weak Supervision Rules

- Dictionary matching must preserve raw character offsets.
- Template augmentation can swap diseases, symptoms, lab names, lab values, and
  medications when the replacement keeps a valid span and type.
- Silver labels must be marked as silver and must not be mixed silently with
  manually verified gold labels.
- Generated examples must pass the same schema validator as model outputs.
- Neural NER training must fail fast unless the actual configured training
  inputs (`seed` plus `silver`, excluding `dev`) cover all five official types.
- Synthetic examples may use aggregate pattern families observed in
  `input.zip`, but must use independently authored text/values and record that
  provenance; individual official notes must never be copied and labeled.

The recorded US-013 optimizer input is exactly seven `seed`+`silver` records
with 21 mentions: 6 symptoms, 4 lab names, 4 lab results, 3 diagnoses, and 4
medications. The held-out `dev` records are excluded from optimizer input. The
organizer archive remains the 100-file unlabeled audit source only (SHA-256
`46fe4a578b2c4478faa7c570b218218f539c0bbf1ea409168ae67a14ad86ca35`). A
strict-neural CUDA batch audit succeeded on all 100 files and validated a
temporary package, but none of those texts or predictions became labels,
training examples, or tuning decisions.

## Test-Set Leakage Guard

The project must include an automated guard for official test-set leakage. The
guard should inspect dataset manifests, split files, training configs, and
tuning configs, not only grep arbitrary text.

The guard fails if an official test input path is used in:

- `seed`, `dev`, or `silver` manifests
- manual annotation inputs
- training configs
- threshold-tuning configs
- scoring/evaluation configs that expect labels

Official path patterns include both extracted directory paths such as
`input/*.txt` and zip-member paths such as `*input.zip::input/*.txt`.

The guard allows official test input paths only for:

- unlabeled `audit` records used for format, style, length, or crash checks
- batch inference and submission packaging

When a path match is ambiguous, the guard should require an explicit allowlist
entry with a reason and split/scope metadata.

## Provenance

Every data source should record:

- source name
- license or access note when known
- creation command or manual annotation note
- split membership
- gold, silver, or exploratory status

If any non-pipeline external reference is used manually, document it as
provenance and keep the reproducible pipeline independent of that step.

## Frozen Private-Like Stress Data

`data/stress/private_like/` is a separate evaluation-only surface. It is not a
fifth training split and must never be referenced by optimizer, prompt tuning,
threshold calibration, or model-selection configuration. The deterministic
builder uses independently authored synthetic notes, current terminology rows,
and the aggregate public-input structure profile above. It does not read or
copy an individual `input.zip` note, label, or pipeline prediction.

The tracked corpus is frozen at fingerprint
`1cadd17de8b760626e1073fe8f0a0974aea782c10f35ae6f729ba74394eade31`.
Before quality evaluation, the builder must reproduce every expected byte and
the validator must confirm raw end-exclusive offsets, official types, canonical
assertion/candidate ordering, known terminology codes, and required edge-case
coverage. A result on this set may create independent follow-up data work; it
must not cause the frozen notes or labels to be revised.
