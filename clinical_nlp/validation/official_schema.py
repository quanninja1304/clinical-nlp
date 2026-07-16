"""Official Round 1 entity and submission package validation."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping


REQUIRED_ENTITY_FIELDS = ("text", "position", "type", "assertions", "candidates")

OFFICIAL_ENTITY_TYPES = (
    "TRIỆU_CHỨNG",
    "TÊN_XÉT_NGHIỆM",
    "KẾT_QUẢ_XÉT_NGHIỆM",
    "CHẨN_ĐOÁN",
    "THUỐC",
)

ASSERTION_LABELS = ("isNegated", "isFamily", "isHistorical")
ASSERTION_ELIGIBLE_TYPES = ("TRIỆU_CHỨNG", "CHẨN_ĐOÁN", "THUỐC")
CANDIDATE_ELIGIBLE_TYPES = ("CHẨN_ĐOÁN", "THUỐC")


@dataclass(frozen=True)
class ValidationIssue:
    """A single schema violation with a stable location."""

    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


class ValidationError(ValueError):
    """Raised when entity JSON or an output package violates the contract."""

    def __init__(self, issues: Iterable[ValidationIssue]):
        self.issues = tuple(issues)
        message = "\n".join(str(issue) for issue in self.issues)
        super().__init__(message)


def validate_entity(
    entity: Any,
    *,
    raw_text: str | None = None,
    path: str = "$",
) -> Mapping[str, Any]:
    """Validate one predicted entity object.

    Returns the original mapping on success and raises ``ValidationError`` with
    all detected issues on failure.
    """

    issues: list[ValidationIssue] = []
    _validate_entity_into(entity, raw_text=raw_text, path=path, issues=issues)
    if issues:
        raise ValidationError(issues)
    return entity


def validate_file_payload(
    payload: Any,
    *,
    raw_text: str | None = None,
    path: str = "$",
) -> list[Mapping[str, Any]]:
    """Validate a per-file JSON payload, which must be a list of entities."""

    issues: list[ValidationIssue] = []
    if not isinstance(payload, list):
        issues.append(ValidationIssue(path, "payload must be a JSON array"))
    else:
        for index, entity in enumerate(payload):
            _validate_entity_into(
                entity,
                raw_text=raw_text,
                path=f"{path}[{index}]",
                issues=issues,
            )

    if issues:
        raise ValidationError(issues)
    return payload


def validate_submission_package(
    zip_path: str | Path,
    *,
    input_dir: str | Path | None = None,
    allow_unreadable_input_texts: bool = False,
    expected_count: int | None = None,
) -> None:
    """Validate ``output.zip`` structure and each contained JSON file.

    When ``input_dir`` is provided, the archive must contain exactly one
    ``output/<stem>.json`` file for every ``<stem>.txt`` source file, and span
    text is checked against the corresponding raw input. Batch inference can
    set ``allow_unreadable_input_texts`` after it has already written a logged
    fallback output for a malformed source file.
    """

    if expected_count is not None and (
        isinstance(expected_count, bool)
        or not isinstance(expected_count, int)
        or expected_count < 1
    ):
        raise ValueError("expected_count must be a positive integer")

    path = Path(zip_path)
    issues: list[ValidationIssue] = []

    if not path.exists():
        raise ValidationError([ValidationIssue(str(path), "zip file does not exist")])
    if not path.is_file():
        raise ValidationError([ValidationIssue(str(path), "path is not a file")])

    try:
        with zipfile.ZipFile(path) as archive:
            _validate_archive_entries(archive, issues)
            input_text_by_json = _load_input_texts(
                input_dir,
                issues,
                allow_unreadable_input_texts=allow_unreadable_input_texts,
            )

            if input_text_by_json is not None:
                _validate_expected_json_names(
                    archive,
                    expected_names=set(input_text_by_json),
                    issues=issues,
                )
            if expected_count is not None:
                official_names = {
                    f"output/{index}.json"
                    for index in range(1, expected_count + 1)
                }
                _validate_expected_json_names(
                    archive,
                    expected_names=official_names,
                    issues=issues,
                )
                if input_text_by_json is not None:
                    _validate_name_sets(
                        set(input_text_by_json),
                        expected_names=official_names,
                        location="input directory",
                        issues=issues,
                    )

            for name in _json_file_names(archive):
                payload = _read_json_from_archive(archive, name, issues)
                if payload is None:
                    continue

                try:
                    validate_file_payload(
                        payload,
                        raw_text=(
                            input_text_by_json.get(name)
                            if input_text_by_json is not None
                            else None
                        ),
                        path=name,
                    )
                except ValidationError as exc:
                    issues.extend(exc.issues)
    except zipfile.BadZipFile as exc:
        issues.append(ValidationIssue(str(path), f"invalid zip file: {exc}"))

    if issues:
        raise ValidationError(issues)


def _validate_entity_into(
    entity: Any,
    *,
    raw_text: str | None,
    path: str,
    issues: list[ValidationIssue],
) -> None:
    if not isinstance(entity, Mapping):
        issues.append(ValidationIssue(path, "entity must be a JSON object"))
        return

    missing = [field for field in REQUIRED_ENTITY_FIELDS if field not in entity]
    for field in missing:
        issues.append(ValidationIssue(_field_path(path, field), "missing required field"))

    extra = sorted(set(entity) - set(REQUIRED_ENTITY_FIELDS))
    for field in extra:
        issues.append(ValidationIssue(_field_path(path, str(field)), "unknown field"))

    text = entity.get("text")
    entity_type = entity.get("type")
    position = entity.get("position")
    assertions = entity.get("assertions")
    candidates = entity.get("candidates")

    if "text" in entity and not isinstance(text, str):
        issues.append(ValidationIssue(_field_path(path, "text"), "must be a string"))

    type_is_valid = _validate_type(entity_type, path, issues) if "type" in entity else False
    _validate_position_and_text(position, text, raw_text, path, issues)
    _validate_assertions(assertions, entity_type, type_is_valid, path, issues)
    _validate_candidates(candidates, entity_type, type_is_valid, path, issues)


def _validate_type(
    entity_type: Any,
    path: str,
    issues: list[ValidationIssue],
) -> bool:
    if not isinstance(entity_type, str):
        issues.append(ValidationIssue(_field_path(path, "type"), "must be a string"))
        return False
    if entity_type not in OFFICIAL_ENTITY_TYPES:
        issues.append(
            ValidationIssue(
                _field_path(path, "type"),
                f"must be one of: {', '.join(OFFICIAL_ENTITY_TYPES)}",
            )
        )
        return False
    return True


def _validate_position_and_text(
    position: Any,
    text: Any,
    raw_text: str | None,
    path: str,
    issues: list[ValidationIssue],
) -> None:
    if position is None:
        return

    position_path = _field_path(path, "position")
    if not isinstance(position, list):
        issues.append(ValidationIssue(position_path, "must be a JSON array"))
        return
    if len(position) != 2:
        issues.append(ValidationIssue(position_path, "must contain [start, end]"))
        return

    start, end = position
    if not _is_int(start) or not _is_int(end):
        issues.append(ValidationIssue(position_path, "start and end must be integers"))
        return
    if start < 0:
        issues.append(ValidationIssue(position_path, "start must be non-negative"))
    if end < start:
        issues.append(ValidationIssue(position_path, "end must be greater than or equal to start"))

    if raw_text is None or start < 0 or end < start:
        return

    if end > len(raw_text):
        issues.append(ValidationIssue(position_path, "end exceeds raw text length"))
        return
    if isinstance(text, str) and raw_text[start:end] != text:
        issues.append(
            ValidationIssue(
                _field_path(path, "text"),
                "must equal raw_text[start:end] using end-exclusive offsets",
            )
        )


def _validate_assertions(
    assertions: Any,
    entity_type: Any,
    type_is_valid: bool,
    path: str,
    issues: list[ValidationIssue],
) -> None:
    if assertions is None:
        return

    assertions_path = _field_path(path, "assertions")
    if not isinstance(assertions, list):
        issues.append(ValidationIssue(assertions_path, "must be a JSON array"))
        return

    seen: set[str] = set()
    valid_labels: list[str] = []
    for index, label in enumerate(assertions):
        item_path = f"{assertions_path}[{index}]"
        if not isinstance(label, str):
            issues.append(ValidationIssue(item_path, "must be a string"))
            continue
        if label not in ASSERTION_LABELS:
            issues.append(
                ValidationIssue(
                    item_path,
                    f"must be one of: {', '.join(ASSERTION_LABELS)}",
                )
            )
            continue
        if label in seen:
            issues.append(ValidationIssue(item_path, "duplicate assertion label"))
            continue
        seen.add(label)
        valid_labels.append(label)

    canonical = [label for label in ASSERTION_LABELS if label in seen]
    if valid_labels and valid_labels != canonical:
        issues.append(
            ValidationIssue(assertions_path, "must use deterministic assertion order")
        )
    if type_is_valid and entity_type not in ASSERTION_ELIGIBLE_TYPES and assertions:
        issues.append(
            ValidationIssue(
                assertions_path,
                "must be [] for test-name and test-result entity types",
            )
        )


def _validate_candidates(
    candidates: Any,
    entity_type: Any,
    type_is_valid: bool,
    path: str,
    issues: list[ValidationIssue],
) -> None:
    if candidates is None:
        return

    candidates_path = _field_path(path, "candidates")
    if not isinstance(candidates, list):
        issues.append(ValidationIssue(candidates_path, "must be a JSON array"))
        return

    seen: set[str] = set()
    for index, code in enumerate(candidates):
        item_path = f"{candidates_path}[{index}]"
        if not isinstance(code, str):
            issues.append(ValidationIssue(item_path, "must be a string code"))
            continue
        if code == "":
            issues.append(ValidationIssue(item_path, "code must not be empty"))
            continue
        if code in seen:
            issues.append(ValidationIssue(item_path, "duplicate candidate code"))
        seen.add(code)

    if type_is_valid and entity_type not in CANDIDATE_ELIGIBLE_TYPES and candidates:
        issues.append(
            ValidationIssue(
                candidates_path,
                "must be [] unless type is CHẨN_ĐOÁN or THUỐC",
            )
        )


def _validate_archive_entries(
    archive: zipfile.ZipFile,
    issues: list[ValidationIssue],
) -> None:
    names = archive.namelist()
    file_names = [name for name in names if not name.endswith("/")]
    json_names = _json_file_names(archive)

    if not json_names:
        issues.append(ValidationIssue("output.zip", "must contain output/*.json files"))

    seen: set[str] = set()
    for name in file_names:
        if name in seen:
            issues.append(ValidationIssue(name, "duplicate archive entry"))
        seen.add(name)

        if not _is_direct_output_json(name):
            issues.append(
                ValidationIssue(name, "archive files must match output/*.json")
            )


def _validate_expected_json_names(
    archive: zipfile.ZipFile,
    *,
    expected_names: set[str],
    issues: list[ValidationIssue],
) -> None:
    actual_names = set(_json_file_names(archive))
    for name in sorted(expected_names - actual_names):
        issues.append(ValidationIssue(name, "missing JSON output for input file"))
    for name in sorted(actual_names - expected_names):
        issues.append(ValidationIssue(name, "extra JSON output without input file"))


def _validate_name_sets(
    actual_names: set[str],
    *,
    expected_names: set[str],
    location: str,
    issues: list[ValidationIssue],
) -> None:
    for name in sorted(expected_names - actual_names):
        issues.append(ValidationIssue(name, f"missing source file in {location}"))
    for name in sorted(actual_names - expected_names):
        issues.append(ValidationIssue(name, f"extra source file in {location}"))


def _load_input_texts(
    input_dir: str | Path | None,
    issues: list[ValidationIssue],
    *,
    allow_unreadable_input_texts: bool,
) -> dict[str, str | None] | None:
    if input_dir is None:
        return None

    path = Path(input_dir)
    if not path.exists():
        issues.append(ValidationIssue(str(path), "input directory does not exist"))
        return {}
    if not path.is_dir():
        issues.append(ValidationIssue(str(path), "input path is not a directory"))
        return {}

    text_files = sorted(file for file in path.glob("*.txt") if file.is_file())
    if not text_files:
        issues.append(ValidationIssue(str(path), "input directory has no .txt files"))

    input_texts: dict[str, str | None] = {}
    for file in text_files:
        json_name = f"output/{file.stem}.json"
        try:
            # Preserve original line endings so package validation checks the
            # same raw character coordinate system used during inference.
            with file.open("r", encoding="utf-8", newline="") as handle:
                input_texts[json_name] = handle.read()
        except UnicodeDecodeError as exc:
            if allow_unreadable_input_texts:
                input_texts[json_name] = None
            else:
                issues.append(ValidationIssue(str(file), f"must be UTF-8 text: {exc}"))
    return input_texts


def _read_json_from_archive(
    archive: zipfile.ZipFile,
    name: str,
    issues: list[ValidationIssue],
) -> Any | None:
    try:
        with archive.open(name) as handle:
            return json.load(io.TextIOWrapper(handle, encoding="utf-8-sig"))
    except UnicodeDecodeError as exc:
        issues.append(ValidationIssue(name, f"must be UTF-8 JSON: {exc}"))
    except json.JSONDecodeError as exc:
        issues.append(ValidationIssue(name, f"invalid JSON: {exc}"))
    return None


def _json_file_names(archive: zipfile.ZipFile) -> list[str]:
    return [
        name
        for name in archive.namelist()
        if not name.endswith("/") and _is_direct_output_json(name)
    ]


def _is_direct_output_json(name: str) -> bool:
    if "\\" in name or ":" in name:
        return False

    parts = PurePosixPath(name).parts
    return (
        len(parts) == 2
        and parts[0] == "output"
        and parts[1] not in {"", ".", ".."}
        and parts[1].endswith(".json")
    )


def _field_path(path: str, field: str) -> str:
    return f"{path}.{field}" if path else field


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
