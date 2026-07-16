"""Release-grade US-012 production freeze and reproduction helpers.

The official input archive is unlabeled and is never exposed as a tuning
surface here.  It is validated, extracted into a temporary directory, passed
to the normal batch CLI, and discarded.  Only hashes, counts, commands, and
small validation reports are suitable for tracked evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from clinical_nlp.runtime import evaluate_runtime_constraints
from clinical_nlp.runtime.production import (
    load_production_config,
    production_config_sha256,
)
from clinical_nlp.validation.official_schema import validate_submission_package


OFFICIAL_FILE_COUNT = 100
FREEZE_EVIDENCE_SCHEMA = "clinical-nlp-final-freeze-evidence-v1"
RUN_REPORT_SCHEMA = "clinical-nlp-production-freeze-run-v1"
REPRODUCTION_REPORT_SCHEMA = "clinical-nlp-production-reproduction-v1"
DEFAULT_EVIDENCE_PATH = Path(
    "docs/stories/epics/E01-clinical-nlp-core/"
    "US-012-final-submission-freeze-evidence.json"
)
OFFLINE_ENVIRONMENT = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


class FreezeValidationError(RuntimeError):
    """Raised when an official production freeze cannot be trusted."""


def sha256_file(path: str | Path) -> str:
    """Hash a file without loading a large artifact into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_official_input_zip(
    input_zip: str | Path,
    *,
    expected_count: int = OFFICIAL_FILE_COUNT,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate the organizer archive without trusting member paths."""

    path = Path(input_zip).resolve()
    if not path.is_file():
        raise FreezeValidationError(f"official input archive does not exist: {path}")
    archive_sha256 = sha256_file(path)
    if expected_sha256 is not None and archive_sha256 != expected_sha256:
        raise FreezeValidationError(
            "official input archive SHA-256 drift: "
            f"expected {expected_sha256}, observed {archive_sha256}"
        )

    expected_files = {
        f"input/{index}.txt" for index in range(1, expected_count + 1)
    }
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise FreezeValidationError("official input archive has duplicate entries")
            for info in infos:
                _validate_safe_zip_member(info)
            actual_files = {info.filename for info in infos if not info.is_dir()}
            if actual_files != expected_files:
                missing = sorted(expected_files - actual_files)
                extra = sorted(actual_files - expected_files)
                raise FreezeValidationError(
                    "official input archive must contain exactly input/1.txt through "
                    f"input/{expected_count}.txt; missing={missing}, extra={extra}"
                )
            bad_member = archive.testzip()
            if bad_member is not None:
                raise FreezeValidationError(
                    f"official input archive CRC failed for {bad_member}"
                )
            total_uncompressed_bytes = sum(
                info.file_size for info in infos if not info.is_dir()
            )
    except zipfile.BadZipFile as exc:
        raise FreezeValidationError(f"invalid official input archive: {exc}") from exc

    return {
        "path": str(path),
        "sha256": archive_sha256,
        "size_bytes": path.stat().st_size,
        "file_count": expected_count,
        "layout": f"input/1.txt..input/{expected_count}.txt",
        "uncompressed_bytes": total_uncompressed_bytes,
        "encrypted_entries": 0,
        "unsafe_entries": 0,
    }


def extract_official_input_zip(
    input_zip: str | Path,
    destination: str | Path,
    *,
    expected_count: int = OFFICIAL_FILE_COUNT,
) -> Path:
    """Extract only the prevalidated numbered files into ``test/input``."""

    inspect_official_input_zip(input_zip, expected_count=expected_count)
    input_dir = Path(destination) / "test" / "input"
    input_dir.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(input_zip) as archive:
        for index in range(1, expected_count + 1):
            member = f"input/{index}.txt"
            (input_dir / f"{index}.txt").write_bytes(archive.read(member))
    return input_dir


def inspect_submission_archive(
    zip_path: str | Path,
    *,
    expected_count: int = OFFICIAL_FILE_COUNT,
) -> dict[str, Any]:
    """Return byte and semantic digests for an exact numbered output archive."""

    path = Path(zip_path).resolve()
    expected_names = [
        f"output/{index}.json" for index in range(1, expected_count + 1)
    ]
    raw_manifest = hashlib.sha256()
    semantic_manifest = hashlib.sha256()
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if names != expected_names:
            raise FreezeValidationError(
                "submission entries must be in deterministic numeric order: "
                f"expected {expected_names}, observed {names}"
            )
        if len(names) != len(set(names)):
            raise FreezeValidationError("submission archive has duplicate entries")
        for name in names:
            raw = archive.read(name)
            try:
                payload = json.loads(raw.decode("utf-8-sig"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise FreezeValidationError(f"invalid JSON entry {name}: {exc}") from exc
            canonical = json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            _update_named_digest(raw_manifest, name, raw)
            _update_named_digest(semantic_manifest, name, canonical)
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "file_count": expected_count,
        "entry_bytes_manifest_sha256": raw_manifest.hexdigest(),
        "canonical_entities_sha256": semantic_manifest.hexdigest(),
        "entry_order": "numeric_1_to_100",
    }


def git_source_state(project_root: str | Path, *, require_clean: bool = True) -> dict[str, Any]:
    """Bind a run to one committed, tracked source tree."""

    root = Path(project_root).resolve()
    commit = _git(root, "rev-parse", "HEAD").strip()
    tree = _git(root, "rev-parse", "HEAD^{tree}").strip()
    branch = _git(root, "branch", "--show-current").strip() or "detached"
    status = _git(root, "status", "--porcelain", "--untracked-files=no").strip()
    clean = not status
    if require_clean and not clean:
        raise FreezeValidationError(
            "tracked source tree is dirty; run the freeze from a clean worktree: "
            + status.replace("\n", "; ")
        )
    return {
        "commit": commit,
        "tree": tree,
        "branch": branch,
        "tracked_tree_clean_before_run": clean,
    }


def run_production_freeze(
    *,
    project_root: str | Path,
    input_zip: str | Path,
    output_dir: str | Path,
    zip_path: str | Path,
    production_config: str | Path = "configs/tuning/selected_thresholds.json",
    runtime_config: str | Path = "configs/runtime_constraints.json",
    expected_input_sha256: str | None = None,
    expected_source_commit: str | None = None,
) -> dict[str, Any]:
    """Run the normal batch CLI once under strict US-012 freeze gates."""

    root = Path(project_root).resolve()
    source = git_source_state(root)
    if expected_source_commit is not None and source["commit"] != expected_source_commit:
        raise FreezeValidationError(
            f"source commit drift: expected {expected_source_commit}, "
            f"observed {source['commit']}"
        )
    input_report = inspect_official_input_zip(
        input_zip,
        expected_sha256=expected_input_sha256,
    )
    config_path = _resolve_from_root(root, production_config)
    runtime_path = _resolve_from_root(root, runtime_config)
    selected = load_production_config(config_path)
    _require_configuration_a(selected)
    guard = evaluate_runtime_constraints(runtime_path, project_root=root)
    if not guard.passed:
        raise FreezeValidationError(
            "runtime constraint guard failed: "
            + json.dumps(guard.to_dict(), ensure_ascii=True, sort_keys=True)
        )

    output_root = Path(output_dir).resolve()
    output_zip = Path(zip_path).resolve()
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="clinical-nlp-us012-input-") as tmpdir:
        input_dir = extract_official_input_zip(input_zip, tmpdir)
        log_path = Path(tmpdir) / "batch_inference_errors.jsonl"
        command = [
            sys.executable,
            str(root / "scripts" / "run_batch_inference.py"),
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_root),
            "--zip-path",
            str(output_zip),
            "--log-path",
            str(log_path),
            "--expected-count",
            str(OFFICIAL_FILE_COUNT),
            "--production-config",
            str(config_path),
            "--runtime-config",
            str(runtime_path),
        ]
        environment = os.environ.copy()
        environment.update(OFFLINE_ENVIRONMENT)
        completed = subprocess.run(
            command,
            cwd=root,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise FreezeValidationError(
                "production batch command failed "
                f"({completed.returncode}): {completed.stderr[-2000:]}"
            )
        try:
            batch_report = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise FreezeValidationError(
                f"production batch did not emit one JSON report: {exc}"
            ) from exc
        _require_successful_batch(batch_report)
        if log_path.exists() and log_path.stat().st_size:
            raise FreezeValidationError(
                "production batch wrote a non-empty error log despite zero-crash requirement"
            )
        validate_submission_package(
            output_zip,
            input_dir=input_dir,
            expected_count=OFFICIAL_FILE_COUNT,
        )

    elapsed_seconds = time.perf_counter() - started
    archive = inspect_submission_archive(output_zip)
    production_report = _mapping(
        batch_report.get("production_configuration"),
        "batch production_configuration",
    )
    if production_report.get("overrides") != []:
        raise FreezeValidationError("final production run must not use config overrides")
    return {
        "schema_version": RUN_REPORT_SCHEMA,
        "status": "passed",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "command": shlex.join(command),
        "offline_environment": dict(OFFLINE_ENVIRONMENT),
        "input": input_report,
        "production_config": {
            "path": selected.source_path_repo_relative.as_posix(),
            "sha256": production_config_sha256(config_path),
            "config_id": selected.config_id,
            "config_version": selected.config_version,
            "selected_configuration": selected.selected_configuration,
            "extraction": selected.extraction.method,
            "assertions": selected.assertion.method,
            "candidates": selected.candidate.method,
            "active_reranker": selected.candidate.active_reranker,
            "uses_external_api": selected.runtime_policy.uses_external_api,
            "network_required": selected.runtime_policy.network_required,
            "overrides": production_report.get("overrides"),
        },
        "runtime_guard": guard.to_dict(),
        "batch": {
            "total_files": batch_report.get("total_files"),
            "succeeded": batch_report.get("succeeded"),
            "failed": batch_report.get("failed"),
            "crash_rate": batch_report.get("crash_rate"),
            "package_validated": batch_report.get("package_validated"),
            "candidate_linking": batch_report.get("candidate_linking"),
            "assertion_prediction": batch_report.get("assertion_prediction"),
            "error_log_records": 0,
        },
        "output": archive,
        "runtime": {
            "elapsed_seconds": elapsed_seconds,
            "device": "cpu",
            "model_weights_loaded": False,
            "gpu_required": False,
            "external_api_used": False,
            "network_used_by_normal_inference": False,
        },
    }


def reproduce_production_freeze(
    reference: Mapping[str, Any],
    *,
    project_root: str | Path,
    input_zip: str | Path,
) -> dict[str, Any]:
    """Rerun from the same clean commit and require byte-identical output."""

    reference_source = _mapping(reference.get("source"), "reference.source")
    reference_input = _mapping(reference.get("input"), "reference.input")
    reference_output = _mapping(reference.get("output"), "reference.output")
    with tempfile.TemporaryDirectory(prefix="clinical-nlp-us012-repro-") as tmpdir:
        root = Path(tmpdir)
        rerun = run_production_freeze(
            project_root=project_root,
            input_zip=input_zip,
            output_dir=root / "output",
            zip_path=root / "output.zip",
            expected_input_sha256=str(reference_input.get("sha256")),
            expected_source_commit=str(reference_source.get("commit")),
        )
    rerun_output = _mapping(rerun.get("output"), "rerun.output")
    comparisons = {
        "output_zip_sha256_match": (
            rerun_output.get("sha256") == reference_output.get("sha256")
        ),
        "entry_bytes_manifest_match": (
            rerun_output.get("entry_bytes_manifest_sha256")
            == reference_output.get("entry_bytes_manifest_sha256")
        ),
        "canonical_entities_match": (
            rerun_output.get("canonical_entities_sha256")
            == reference_output.get("canonical_entities_sha256")
        ),
        "file_count_match": rerun_output.get("file_count") == OFFICIAL_FILE_COUNT,
        "source_commit_match": (
            _mapping(rerun.get("source"), "rerun.source").get("commit")
            == reference_source.get("commit")
        ),
    }
    passed = all(comparisons.values())
    return {
        "schema_version": REPRODUCTION_REPORT_SCHEMA,
        "status": "passed" if passed else "failed",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "comparisons": comparisons,
        "reference_output": dict(reference_output),
        "rerun_output": dict(rerun_output),
        "source": rerun.get("source"),
        "batch": rerun.get("batch"),
    }


def validate_freeze_evidence(
    evidence_path: str | Path = DEFAULT_EVIDENCE_PATH,
    *,
    project_root: str | Path = ".",
    package_path: str | Path | None = None,
    input_zip: str | Path | None = None,
) -> dict[str, Any]:
    """Validate committed evidence, optionally against local runtime artifacts."""

    root = Path(project_root).resolve()
    path = _resolve_from_root(root, evidence_path)
    try:
        evidence = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeValidationError(f"cannot read freeze evidence {path}: {exc}") from exc
    if not isinstance(evidence, Mapping):
        raise FreezeValidationError("freeze evidence must be a JSON object")
    _require_equal(evidence.get("schema_version"), FREEZE_EVIDENCE_SCHEMA, "schema_version")
    _require_equal(evidence.get("story"), "US-012", "story")
    _require_equal(evidence.get("status"), "completed", "status")

    source = _mapping(evidence.get("source"), "source")
    for field in ("commit", "tree"):
        value = source.get(field)
        if not isinstance(value, str) or len(value) != 40:
            raise FreezeValidationError(f"source.{field} must be a 40-character Git hash")
    _require_equal(source.get("tracked_tree_clean_before_run"), True, "source clean proof")
    _git(root, "cat-file", "-e", f"{source['commit']}^{{commit}}")

    production = _mapping(evidence.get("production_config"), "production_config")
    config_path = _resolve_from_root(root, str(production.get("path")))
    selected = load_production_config(config_path)
    _require_configuration_a(selected)
    _require_equal(
        production.get("sha256"),
        production_config_sha256(config_path),
        "production config SHA-256",
    )

    artifacts = _mapping(evidence.get("tracked_artifacts"), "tracked_artifacts")
    for label, record in artifacts.items():
        item = _mapping(record, f"tracked_artifacts.{label}")
        artifact_path = _resolve_from_root(root, str(item.get("path")))
        _require_equal(item.get("sha256"), sha256_file(artifact_path), f"{label} SHA-256")

    output = _mapping(evidence.get("output"), "output")
    for field, expected in {
        "file_count": OFFICIAL_FILE_COUNT,
        "succeeded": OFFICIAL_FILE_COUNT,
        "failed": 0,
        "crash_rate": 0.0,
        "package_validated": True,
        "error_log_records": 0,
    }.items():
        _require_equal(output.get(field), expected, f"output.{field}")
    for field in ("sha256", "entry_bytes_manifest_sha256", "canonical_entities_sha256"):
        value = output.get(field)
        if not isinstance(value, str) or len(value) != 64:
            raise FreezeValidationError(f"output.{field} must be a SHA-256 digest")

    reproduction = _mapping(evidence.get("reproduction"), "reproduction")
    _require_equal(reproduction.get("status"), "passed", "reproduction.status")
    comparisons = _mapping(reproduction.get("comparisons"), "reproduction.comparisons")
    if not comparisons or any(value is not True for value in comparisons.values()):
        raise FreezeValidationError("all reproduction comparisons must be true")

    governance = _mapping(evidence.get("data_governance"), "data_governance")
    for field in (
        "input_used_for_labels",
        "input_used_for_training",
        "input_used_for_threshold_tuning",
        "input_used_for_model_or_config_selection",
        "stress_used_for_tuning_or_selection",
    ):
        _require_equal(governance.get(field), False, f"data_governance.{field}")

    commands = evidence.get("commands")
    if not isinstance(commands, list) or not commands:
        raise FreezeValidationError("commands must contain executed verification records")
    for index, command in enumerate(commands):
        item = _mapping(command, f"commands[{index}]")
        _require_equal(item.get("status"), "passed", f"commands[{index}].status")
        _require_equal(item.get("exit_code"), 0, f"commands[{index}].exit_code")

    if package_path is not None:
        if input_zip is None:
            raise FreezeValidationError("input_zip is required for full package validation")
        input_report = inspect_official_input_zip(input_zip)
        evidence_input = _mapping(evidence.get("input"), "input")
        _require_equal(input_report["sha256"], evidence_input.get("sha256"), "input SHA-256")
        with tempfile.TemporaryDirectory(prefix="clinical-nlp-us012-check-") as tmpdir:
            input_dir = extract_official_input_zip(input_zip, tmpdir)
            validate_submission_package(
                package_path,
                input_dir=input_dir,
                expected_count=OFFICIAL_FILE_COUNT,
            )
        observed = inspect_submission_archive(package_path)
        for field in (
            "sha256",
            "file_count",
            "entry_bytes_manifest_sha256",
            "canonical_entities_sha256",
        ):
            _require_equal(observed.get(field), output.get(field), f"local output.{field}")

    return {
        "passed": True,
        "evidence_path": str(path),
        "source_commit": source["commit"],
        "selected_configuration": selected.selected_configuration,
        "output_sha256": output["sha256"],
        "output_file_count": output["file_count"],
        "local_package_checked": package_path is not None,
    }


def write_json_report(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Write a local runtime report outside tracked evidence."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(dict(payload), ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _validate_safe_zip_member(info: zipfile.ZipInfo) -> None:
    name = info.filename
    if "\\" in name or ":" in name:
        raise FreezeValidationError(f"unsafe archive member path: {name}")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise FreezeValidationError(f"unsafe archive member path: {name}")
    if info.flag_bits & 0x1:
        raise FreezeValidationError(f"encrypted archive member is not allowed: {name}")
    mode = (info.external_attr >> 16) & 0xFFFF
    if mode and stat.S_ISLNK(mode):
        raise FreezeValidationError(f"symlink archive member is not allowed: {name}")


def _require_configuration_a(config: Any) -> None:
    modes = (
        config.extraction.method,
        config.assertion.method,
        config.candidate.method,
        config.candidate.active_reranker,
    )
    if config.selected_configuration != "A" or modes != (
        "rule",
        "rule",
        "alias",
        "none",
    ):
        raise FreezeValidationError(
            "US-012 must use selected Configuration A rule/rule/alias/none; "
            f"observed {config.selected_configuration}/{modes}"
        )
    if config.runtime_policy.uses_external_api or config.runtime_policy.network_required:
        raise FreezeValidationError("selected production config is not local-only")


def _require_successful_batch(report: Mapping[str, Any]) -> None:
    expected = {
        "total_files": OFFICIAL_FILE_COUNT,
        "succeeded": OFFICIAL_FILE_COUNT,
        "failed": 0,
        "crash_rate": 0.0,
        "package_validated": True,
    }
    for field, value in expected.items():
        _require_equal(report.get(field), value, f"batch.{field}")
    production = _mapping(report.get("production_configuration"), "batch production config")
    _require_equal(production.get("selected_configuration"), "A", "batch selected config")
    _require_equal(production.get("overrides"), [], "batch config overrides")
    candidate = _mapping(report.get("candidate_linking"), "batch candidate report")
    _require_equal(candidate.get("requested_method"), "alias", "candidate requested method")
    _require_equal(candidate.get("effective_method"), "alias", "candidate effective method")
    assertion = _mapping(report.get("assertion_prediction"), "batch assertion report")
    _require_equal(assertion.get("requested_method"), "rule", "assertion requested method")
    _require_equal(assertion.get("llm_calls"), 0, "assertion LLM calls")


def _update_named_digest(digest: Any, name: str, value: bytes) -> None:
    encoded_name = name.encode("utf-8")
    digest.update(len(encoded_name).to_bytes(4, "big"))
    digest.update(encoded_name)
    digest.update(len(value).to_bytes(8, "big"))
    digest.update(value)


def _git(root: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ("git", *arguments),
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise FreezeValidationError(
            f"git {' '.join(arguments)} failed: {completed.stderr.strip()}"
        )
    return completed.stdout


def _resolve_from_root(root: Path, path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise FreezeValidationError(f"{location} must be an object")
    return value


def _require_equal(observed: Any, expected: Any, location: str) -> None:
    if observed != expected:
        raise FreezeValidationError(
            f"{location} mismatch: expected {expected!r}, observed {observed!r}"
        )


__all__ = [
    "DEFAULT_EVIDENCE_PATH",
    "FREEZE_EVIDENCE_SCHEMA",
    "FreezeValidationError",
    "OFFICIAL_FILE_COUNT",
    "extract_official_input_zip",
    "git_source_state",
    "inspect_official_input_zip",
    "inspect_submission_archive",
    "reproduce_production_freeze",
    "run_production_freeze",
    "sha256_file",
    "validate_freeze_evidence",
    "write_json_report",
]
