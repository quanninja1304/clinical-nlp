# Minimal Local Terminology Resources

These TSV files are deliberately small local fixtures for US-004. They prove the
ICD-10/RxNorm ingestion path, deterministic index build, and Vietnamese alias
provenance without requiring network access during inference.

The current slice combines:

- minimal local ICD-10/RxNorm fixture rows used by seed/dev data
- official-task example candidate rows for GERD (`K21.0`, `K21.9`),
  Chlorpheniramine (`360047`), and Capsaicin (`1660761`)
- Vietnamese ICD-10 bridge aliases with explicit provenance

The public `input.zip` files are unlabeled and are not used to assign codes.
Aggregate public-data findings only guide priorities: medication surfaces tend
to be English generic names that can match RxNorm directly, while diagnosis
surfaces need more Vietnamese-to-ICD bridge aliases.

Replace or extend these files with licensed full resources when available. Keep
the same local TSV shape so downstream data generation and candidate linking can
remain reproducible.
