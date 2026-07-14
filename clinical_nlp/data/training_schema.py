"""Validation for seed/dev/silver/audit training data artifacts."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from clinical_nlp.terminology import build_default_terminology_indexes
from clinical_nlp.validation.official_schema import (
    ASSERTION_LABELS,
    OFFICIAL_ENTITY_TYPES,
    ValidationError,
    validate_file_payload,
)


SPLITS = ("seed", "dev", "silver", "audit")
GOLD_SPLITS = ("seed", "dev")
NER_TRAINING_SPLITS = ("seed", "silver")
DIAGNOSIS_TYPE = OFFICIAL_ENTITY_TYPES[3]
MEDICATION_TYPE = OFFICIAL_ENTITY_TYPES[4]


class DataValidationError(ValueError):
    """Raised when training data artifacts violate the data contract."""

    def __init__(self, issues: list[str]):
        self.issues = tuple(issues)
        super().__init__("\n".join(self.issues))


@dataclass(frozen=True)
class DataValidationReport:
    split_counts: dict[str, int]
    entity_type_counts: dict[str, int]
    training_entity_type_counts: dict[str, int]
    assertion_counts: dict[str, int]
    candidate_entity_counts: dict[str, int]
    gold_entity_type_counts: dict[str, int]
    gold_assertion_counts: dict[str, int]
    gold_candidate_entity_counts: dict[str, int]
    source_counts: dict[str, int]
    label_status_counts: dict[str, int]
    structure_summary: dict[str, dict[str, int]]
    public_test_audit: dict[str, Any]
    known_silver_label_failure_modes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "split_counts": self.split_counts,
            "entity_type_counts": self.entity_type_counts,
            "training_entity_type_counts": self.training_entity_type_counts,
            "assertion_counts": self.assertion_counts,
            "candidate_entity_counts": self.candidate_entity_counts,
            "gold_entity_type_counts": self.gold_entity_type_counts,
            "gold_assertion_counts": self.gold_assertion_counts,
            "gold_candidate_entity_counts": self.gold_candidate_entity_counts,
            "source_counts": self.source_counts,
            "label_status_counts": self.label_status_counts,
            "structure_summary": self.structure_summary,
            "public_test_audit": self.public_test_audit,
            "known_silver_label_failure_modes": list(
                self.known_silver_label_failure_modes
            ),
        }


def validate_training_data(root: str | Path = "data/training") -> DataValidationReport:
    """Validate local training/dev data and return distribution summaries."""

    root_path = Path(root)
    issues: list[str] = []
    manifest = _read_json(root_path / "manifest.json", issues)
    if not isinstance(manifest, Mapping):
        raise DataValidationError(issues or ["manifest.json must be a JSON object"])

    split_records: dict[str, list[Mapping[str, Any]]] = {}
    for split in SPLITS:
        split_info = _mapping_at(manifest, ("splits", split), issues)
        if split_info is None:
            continue
        split_path = root_path / _required_string(split_info, "path", f"splits.{split}", issues)
        split_records[split] = _read_jsonl(split_path, issues)

    terminology_root = manifest.get("terminology_root", "data/terminology/minimal")
    indexes = build_default_terminology_indexes(terminology_root)
    known_icd10_codes = set(indexes["icd10"].terms_by_code)
    known_rxnorm_codes = set(indexes["rxnorm"].terms_by_code)

    split_counts: Counter[str] = Counter()
    entity_type_counts: Counter[str] = Counter()
    training_entity_type_counts: Counter[str] = Counter()
    assertion_counts: Counter[str] = Counter()
    candidate_entity_counts: Counter[str] = Counter()
    gold_entity_type_counts: Counter[str] = Counter()
    gold_assertion_counts: Counter[str] = Counter()
    gold_candidate_entity_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    label_status_counts: Counter[str] = Counter()
    non_empty_counts: Counter[str] = Counter()
    template_like_counts: Counter[str] = Counter()

    for split, records in split_records.items():
        for record_index, record in enumerate(records, start=1):
            location = f"{split}[{record_index}]"
            _validate_record_shape(record, split, location, issues)
            text = record.get("text", "")
            entities = record.get("entities", [])
            if isinstance(text, str) and text:
                non_empty_counts[split] += 1
                if _has_numbered_section_header(text):
                    template_like_counts[split] += 1
            try:
                validate_file_payload(entities, raw_text=text, path=f"{location}.entities")
            except ValidationError as exc:
                issues.extend(str(issue) for issue in exc.issues)

            split_counts[split] += 1
            label_status_counts[str(record.get("label_status", ""))] += 1
            source = record.get("source", {})
            if isinstance(source, Mapping):
                source_counts[str(source.get("name", ""))] += 1

            for entity in entities if isinstance(entities, list) else []:
                entity_type = entity.get("type")
                entity_type_counts[entity_type] += 1
                if split in NER_TRAINING_SPLITS:
                    training_entity_type_counts[entity_type] += 1
                if split in GOLD_SPLITS:
                    gold_entity_type_counts[entity_type] += 1
                for assertion in entity.get("assertions", []):
                    assertion_counts[assertion] += 1
                    if split in GOLD_SPLITS:
                        gold_assertion_counts[assertion] += 1
                _validate_candidate_codes(
                    entity,
                    known_icd10_codes=known_icd10_codes,
                    known_rxnorm_codes=known_rxnorm_codes,
                    location=location,
                    issues=issues,
                )
                if entity.get("candidates"):
                    candidate_entity_counts[entity_type] += 1
                    if split in GOLD_SPLITS:
                        gold_candidate_entity_counts[entity_type] += 1

    _validate_coverage(
        entity_type_counts,
        training_entity_type_counts,
        assertion_counts,
        candidate_entity_counts,
        gold_entity_type_counts,
        gold_assertion_counts,
        gold_candidate_entity_counts,
        issues,
    )
    _validate_manifest_provenance(manifest, issues)
    _validate_public_test_audit(manifest, issues)
    _validate_template_alignment(non_empty_counts, template_like_counts, issues)

    if issues:
        raise DataValidationError(issues)

    return DataValidationReport(
        split_counts={split: split_counts[split] for split in SPLITS},
        entity_type_counts=dict(sorted(entity_type_counts.items())),
        training_entity_type_counts={
            entity_type: training_entity_type_counts[entity_type]
            for entity_type in OFFICIAL_ENTITY_TYPES
        },
        assertion_counts={label: assertion_counts[label] for label in ASSERTION_LABELS},
        candidate_entity_counts=dict(sorted(candidate_entity_counts.items())),
        gold_entity_type_counts=dict(sorted(gold_entity_type_counts.items())),
        gold_assertion_counts={label: gold_assertion_counts[label] for label in ASSERTION_LABELS},
        gold_candidate_entity_counts=dict(sorted(gold_candidate_entity_counts.items())),
        source_counts=dict(sorted(source_counts.items())),
        label_status_counts=dict(sorted(label_status_counts.items())),
        structure_summary={
            "non_empty_records": {split: non_empty_counts[split] for split in SPLITS},
            "template_like_records": {split: template_like_counts[split] for split in SPLITS},
        },
        public_test_audit=dict(manifest.get("public_test_audit", {})),
        known_silver_label_failure_modes=tuple(
            manifest.get("known_silver_label_failure_modes", [])
        ),
    )


def _validate_record_shape(
    record: Mapping[str, Any],
    split: str,
    location: str,
    issues: list[str],
) -> None:
    required_fields = (
        "id",
        "split",
        "text",
        "input_path",
        "label_status",
        "source",
        "entities",
    )
    for field in required_fields:
        if field not in record:
            issues.append(f"{location}: missing required field {field}")

    if record.get("split") != split:
        issues.append(f"{location}: split field must be {split}")
    if not isinstance(record.get("text"), str):
        issues.append(f"{location}: text must be a string")
    if not isinstance(record.get("entities"), list):
        issues.append(f"{location}: entities must be a list")

    label_status = record.get("label_status")
    if split in GOLD_SPLITS and label_status != "gold":
        issues.append(f"{location}: {split} records must be gold")
    if split == "silver" and label_status != "silver":
        issues.append(f"{location}: silver records must be marked silver")
    if split == "audit":
        if label_status != "exploratory":
            issues.append(f"{location}: audit records must be exploratory")
        if record.get("entities"):
            issues.append(f"{location}: audit records must not contain labels")

    source = record.get("source")
    if not isinstance(source, Mapping):
        issues.append(f"{location}: source must be an object")
        return
    for field in ("name", "license", "generation_command"):
        if not source.get(field):
            issues.append(f"{location}.source: missing {field}")


def _validate_candidate_codes(
    entity: Mapping[str, Any],
    *,
    known_icd10_codes: set[str],
    known_rxnorm_codes: set[str],
    location: str,
    issues: list[str],
) -> None:
    entity_type = entity.get("type")
    candidates = entity.get("candidates", [])
    if entity_type == DIAGNOSIS_TYPE:
        unknown = sorted(set(candidates) - known_icd10_codes)
        if unknown:
            issues.append(f"{location}: unknown ICD-10 candidate code(s): {unknown}")
    elif entity_type == MEDICATION_TYPE:
        unknown = sorted(set(candidates) - known_rxnorm_codes)
        if unknown:
            issues.append(f"{location}: unknown RxNorm candidate code(s): {unknown}")


def _validate_coverage(
    entity_type_counts: Counter[str],
    training_entity_type_counts: Counter[str],
    assertion_counts: Counter[str],
    candidate_entity_counts: Counter[str],
    gold_entity_type_counts: Counter[str],
    gold_assertion_counts: Counter[str],
    gold_candidate_entity_counts: Counter[str],
    issues: list[str],
) -> None:
    missing_types = [entity_type for entity_type in OFFICIAL_ENTITY_TYPES if not entity_type_counts[entity_type]]
    if missing_types:
        issues.append(f"seed/dev/silver data missing entity type coverage: {missing_types}")

    missing_training_types = [
        entity_type
        for entity_type in OFFICIAL_ENTITY_TYPES
        if not training_entity_type_counts[entity_type]
    ]
    if missing_training_types:
        issues.append(
            "seed/silver NER training data missing entity type coverage: "
            f"{missing_training_types}"
        )

    missing_gold_types = [
        entity_type
        for entity_type in OFFICIAL_ENTITY_TYPES
        if not gold_entity_type_counts[entity_type]
    ]
    if missing_gold_types:
        issues.append(f"seed/dev gold data missing entity type coverage: {missing_gold_types}")

    missing_assertions = [label for label in ASSERTION_LABELS if not assertion_counts[label]]
    if missing_assertions:
        issues.append(f"data missing assertion coverage: {missing_assertions}")

    missing_gold_assertions = [
        label for label in ASSERTION_LABELS if not gold_assertion_counts[label]
    ]
    if missing_gold_assertions:
        issues.append(f"seed/dev gold data missing assertion coverage: {missing_gold_assertions}")

    if not candidate_entity_counts[DIAGNOSIS_TYPE]:
        issues.append("data missing diagnosis candidate labels")
    if not candidate_entity_counts[MEDICATION_TYPE]:
        issues.append("data missing medication candidate labels")
    if not gold_candidate_entity_counts[DIAGNOSIS_TYPE]:
        issues.append("seed/dev gold data missing diagnosis candidate labels")
    if not gold_candidate_entity_counts[MEDICATION_TYPE]:
        issues.append("seed/dev gold data missing medication candidate labels")


def _validate_manifest_provenance(manifest: Mapping[str, Any], issues: list[str]) -> None:
    if not manifest.get("generation_commands"):
        issues.append("manifest missing generation_commands")
    if not manifest.get("known_silver_label_failure_modes"):
        issues.append("manifest missing known_silver_label_failure_modes")


def _validate_public_test_audit(manifest: Mapping[str, Any], issues: list[str]) -> None:
    audit = manifest.get("public_test_audit")
    if not isinstance(audit, Mapping):
        issues.append("manifest missing public_test_audit")
        return

    required_fields = (
        "source_zip",
        "zip_layout",
        "file_count",
        "length_chars",
        "numbered_header_files",
        "allowed_usage",
        "forbidden_usage",
    )
    for field in required_fields:
        if field not in audit:
            issues.append(f"manifest public_test_audit missing {field}")

    if audit.get("zip_layout") != "input/1.txt..input/100.txt":
        issues.append("manifest public_test_audit.zip_layout must record input/1.txt..input/100.txt")
    if audit.get("file_count") != 100:
        issues.append("manifest public_test_audit.file_count must be 100")
    if not isinstance(audit.get("length_chars"), Mapping):
        issues.append("manifest public_test_audit.length_chars must be an object")

    patterns = [str(pattern) for pattern in manifest.get("official_test_path_patterns", [])]
    if "input/*.txt" not in patterns:
        issues.append("manifest official_test_path_patterns must include input/*.txt")
    if "*input.zip::input/*.txt" not in patterns:
        issues.append("manifest official_test_path_patterns must include *input.zip::input/*.txt")


def _validate_template_alignment(
    non_empty_counts: Counter[str],
    template_like_counts: Counter[str],
    issues: list[str],
) -> None:
    for split in ("seed", "dev", "silver"):
        if template_like_counts[split] < non_empty_counts[split]:
            issues.append(
                f"{split} non-empty records must use numbered section-template structure"
            )


def _has_numbered_section_header(text: str) -> bool:
    return re.search(r"(?m)^\s*\d+\.\s+\S", text) is not None


def _read_json(path: Path, issues: list[str]) -> Any:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            return json.load(handle)
    except OSError as exc:
        issues.append(f"{path}: {exc}")
    except json.JSONDecodeError as exc:
        issues.append(f"{path}: invalid JSON: {exc}")
    return None


def _read_jsonl(path: Path, issues: list[str]) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    issues.append(f"{path}:{line_number}: invalid JSON: {exc}")
                    continue
                if not isinstance(record, Mapping):
                    issues.append(f"{path}:{line_number}: record must be an object")
                    continue
                records.append(record)
    except OSError as exc:
        issues.append(f"{path}: {exc}")
    return records


def _mapping_at(
    manifest: Mapping[str, Any],
    path: tuple[str, ...],
    issues: list[str],
) -> Mapping[str, Any] | None:
    current: Any = manifest
    for part in path:
        if not isinstance(current, Mapping) or part not in current:
            issues.append(f"manifest missing {'.'.join(path)}")
            return None
        current = current[part]
    if not isinstance(current, Mapping):
        issues.append(f"manifest {'.'.join(path)} must be an object")
        return None
    return current


def _required_string(
    value: Mapping[str, Any],
    field: str,
    location: str,
    issues: list[str],
) -> str:
    field_value = value.get(field)
    if not isinstance(field_value, str) or not field_value:
        issues.append(f"{location}: missing string field {field}")
        return ""
    return field_value
