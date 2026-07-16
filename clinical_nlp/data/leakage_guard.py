"""Structured official test-set leakage guard."""

from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


BLOCKED_PURPOSES = {
    "manual_annotation",
    "training",
    "threshold_tuning",
    "labeled_evaluation",
    "stress_evaluation",
}
BLOCKED_SPLITS = {"seed", "dev", "silver"}
ALLOWED_PURPOSES = {"audit", "batch_inference", "submission_packaging"}


@dataclass(frozen=True)
class LeakageIssue:
    location: str
    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.location}: {self.path}: {self.message}"


@dataclass(frozen=True)
class LeakageReport:
    references_checked: int
    official_references: int
    issues: tuple[LeakageIssue, ...]

    @property
    def passed(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, object]:
        return {
            "references_checked": self.references_checked,
            "official_references": self.official_references,
            "passed": self.passed,
            "issues": [
                {
                    "location": issue.location,
                    "path": issue.path,
                    "message": issue.message,
                }
                for issue in self.issues
            ],
        }


@dataclass(frozen=True)
class _Reference:
    path: str
    location: str
    purpose: str
    split: str | None
    uses_labels: bool
    label_status: str | None


def check_test_set_leakage(
    root: str | Path = "data/training",
    *,
    scope: str = "all",
) -> LeakageReport:
    """Inspect manifest, split files, and configs for official test leakage."""

    root_path = Path(root)
    manifest = _read_json(root_path / "manifest.json")
    patterns = tuple(manifest.get("official_test_path_patterns", []))
    allowlist = tuple(manifest.get("official_test_allowlist", []))
    references = tuple(_collect_references(root_path, manifest, scope=scope))

    issues: list[LeakageIssue] = []
    official_count = 0
    for reference in references:
        if not _matches_any(reference.path, patterns):
            continue
        official_count += 1
        issues.extend(_validate_official_reference(reference, allowlist))

    return LeakageReport(
        references_checked=len(references),
        official_references=official_count,
        issues=tuple(issues),
    )


def _collect_references(
    root_path: Path,
    manifest: Mapping[str, Any],
    *,
    scope: str,
) -> list[_Reference]:
    references: list[_Reference] = []

    if scope in {
        "all",
        "data",
        "training",
        "candidate_linking",
        "llm_adapter",
    }:
        references.extend(_split_references(root_path, manifest))
        references.extend(_manual_annotation_references(manifest))

    if scope in {
        "all",
        "training",
        "tuning",
        "candidate_linking",
        "llm_adapter",
        "stress_eval",
    }:
        references.extend(_config_references(root_path, manifest, scope=scope))

    return references


def _split_references(
    root_path: Path,
    manifest: Mapping[str, Any],
) -> list[_Reference]:
    references: list[_Reference] = []
    splits = manifest.get("splits", {})
    if not isinstance(splits, Mapping):
        return references

    for split, split_info in splits.items():
        if not isinstance(split_info, Mapping):
            continue
        split_path = root_path / str(split_info.get("path", ""))
        for row_number, record in _read_jsonl(split_path):
            input_path = record.get("input_path")
            if not input_path:
                continue
            entities = record.get("entities", [])
            references.append(
                _Reference(
                    path=str(input_path),
                    location=f"{split_path}:{row_number}.input_path",
                    purpose=str(split_info.get("purpose", split)),
                    split=str(split),
                    uses_labels=bool(entities),
                    label_status=record.get("label_status"),
                )
            )
    return references


def _manual_annotation_references(manifest: Mapping[str, Any]) -> list[_Reference]:
    references: list[_Reference] = []
    for index, input_path in enumerate(manifest.get("manual_annotation_inputs", [])):
        references.append(
            _Reference(
                path=str(input_path),
                location=f"manifest.manual_annotation_inputs[{index}]",
                purpose="manual_annotation",
                split=None,
                uses_labels=True,
                label_status="gold",
            )
        )
    return references


def _config_references(
    root_path: Path,
    manifest: Mapping[str, Any],
    *,
    scope: str,
) -> list[_Reference]:
    references: list[_Reference] = []
    configs = manifest.get("configs", [])
    if not isinstance(configs, list):
        return references

    for config_index, config_info in enumerate(configs):
        if not isinstance(config_info, Mapping):
            continue
        purpose = str(config_info.get("purpose", "unknown"))
        if scope == "training" and purpose not in {"training", "manual_annotation"}:
            continue
        if scope == "tuning" and purpose not in {"threshold_tuning", "labeled_evaluation"}:
            continue
        if scope == "stress_eval" and purpose != "stress_evaluation":
            continue

        config_path = root_path / str(config_info.get("path", ""))
        config = _read_json(config_path)
        for path_index, input_path in enumerate(config.get("input_paths", [])):
            references.append(
                _Reference(
                    path=str(input_path),
                    location=f"{config_path}.input_paths[{path_index}]",
                    purpose=str(config.get("purpose", purpose)),
                    split=None,
                    uses_labels=bool(config.get("uses_labels", False)),
                    label_status=None,
                )
            )
    return references


def _validate_official_reference(
    reference: _Reference,
    allowlist: tuple[Any, ...],
) -> list[LeakageIssue]:
    issues: list[LeakageIssue] = []
    allowlisted = _is_allowlisted(reference, allowlist)

    if reference.split in BLOCKED_SPLITS or reference.purpose in BLOCKED_PURPOSES:
        issues.append(
            LeakageIssue(
                reference.location,
                reference.path,
                "official test path is not allowed in labeled data, training, tuning, or manual annotation inputs",
            )
        )
        return issues

    if reference.split == "audit" or reference.purpose in ALLOWED_PURPOSES:
        if reference.uses_labels or (
            reference.label_status is not None and reference.label_status != "exploratory"
        ):
            issues.append(
                LeakageIssue(
                    reference.location,
                    reference.path,
                    "allowed official test references must be unlabeled exploratory/audit records",
                )
            )
        if not allowlisted:
            issues.append(
                LeakageIssue(
                    reference.location,
                    reference.path,
                    "official test path requires explicit allowlist metadata with reason and split/scope",
                )
            )
        return issues

    issues.append(
        LeakageIssue(
            reference.location,
            reference.path,
            "ambiguous official test path reference requires explicit allowed scope",
        )
    )
    return issues


def _is_allowlisted(reference: _Reference, allowlist: tuple[Any, ...]) -> bool:
    for entry in allowlist:
        if not isinstance(entry, Mapping):
            continue
        pattern = entry.get("path_pattern")
        reason = entry.get("reason")
        scope = entry.get("scope")
        split = entry.get("split")
        if not pattern or not reason or not scope:
            continue
        if scope != reference.purpose and scope != reference.split:
            continue
        if split and reference.split and split != reference.split:
            continue
        if _matches_pattern(reference.path, str(pattern)):
            return True
    return False


def _matches_any(path: str, patterns: tuple[Any, ...]) -> bool:
    return any(_matches_pattern(path, str(pattern)) for pattern in patterns)


def _matches_pattern(path: str, pattern: str) -> bool:
    normalized_path = path.replace("\\", "/").casefold()
    normalized_pattern = pattern.replace("\\", "/").casefold()
    return fnmatch.fnmatch(normalized_path, normalized_pattern)


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return {}
    if not isinstance(data, Mapping):
        return {}
    return data


def _read_jsonl(path: Path) -> list[tuple[int, Mapping[str, Any]]]:
    rows: list[tuple[int, Mapping[str, Any]]] = []
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                record = json.loads(stripped)
                if isinstance(record, Mapping):
                    rows.append((line_number, record))
    except FileNotFoundError:
        return rows
    return rows
