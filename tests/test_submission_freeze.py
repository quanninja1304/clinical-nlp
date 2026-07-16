import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from clinical_nlp.batch import run_batch_inference
from clinical_nlp.reproducibility import freeze
from clinical_nlp.reproducibility.freeze import (
    FREEZE_EVIDENCE_SCHEMA,
    FreezeValidationError,
    extract_official_input_zip,
    inspect_official_input_zip,
    inspect_submission_archive,
    run_production_freeze,
    sha256_file,
    validate_freeze_evidence,
)
from clinical_nlp.validation.official_schema import (
    ValidationError,
    validate_submission_package,
)


ROOT = Path(__file__).resolve().parents[1]


def _write_input_zip(path, *, count=100, extra_name=None):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("input/", b"")
        for index in range(1, count + 1):
            archive.writestr(f"input/{index}.txt", b"")
        if extra_name is not None:
            archive.writestr(extra_name, b"unsafe")


def _write_output_zip(path, *, count=100):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index in range(1, count + 1):
            archive.writestr(f"output/{index}.json", "[]")


def test_official_input_archive_requires_exact_safe_numbered_members(tmp_path):
    path = tmp_path / "input.zip"
    _write_input_zip(path)

    report = inspect_official_input_zip(path)

    assert report["file_count"] == 100
    assert report["sha256"] == sha256_file(path)
    assert report["unsafe_entries"] == 0


def test_official_input_archive_rejects_missing_or_unsafe_members(tmp_path):
    missing = tmp_path / "missing.zip"
    unsafe = tmp_path / "unsafe.zip"
    _write_input_zip(missing, count=99)
    _write_input_zip(unsafe, extra_name="../escape.txt")

    with pytest.raises(FreezeValidationError, match="exactly input/1.txt"):
        inspect_official_input_zip(missing)
    with pytest.raises(FreezeValidationError, match="unsafe archive member"):
        inspect_official_input_zip(unsafe)


def test_safe_input_staging_uses_test_input_and_writes_only_expected_files(tmp_path):
    archive = tmp_path / "input.zip"
    _write_input_zip(archive)

    input_dir = extract_official_input_zip(archive, tmp_path / "stage")

    assert input_dir.relative_to(tmp_path) == Path("stage/test/input")
    assert len(list(input_dir.glob("*.txt"))) == 100
    assert not (tmp_path / "escape.txt").exists()


def test_submission_validator_expected_count_rejects_99_file_package(tmp_path):
    package = tmp_path / "output.zip"
    _write_output_zip(package, count=99)

    with pytest.raises(ValidationError, match="output/100.json"):
        validate_submission_package(package, expected_count=100)


def test_batch_archives_are_byte_reproducible(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "1.txt").write_text("Chan doan viem phoi.", encoding="utf-8")
    (input_dir / "2.txt").write_text("", encoding="utf-8")

    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"
    run_batch_inference(input_dir, output_dir=tmp_path / "first", zip_path=first)
    run_batch_inference(input_dir, output_dir=tmp_path / "second", zip_path=second)

    assert first.read_bytes() == second.read_bytes()
    assert inspect_submission_archive(first, expected_count=2) == {
        **inspect_submission_archive(second, expected_count=2),
        "path": str(first.resolve()),
    }


def test_production_freeze_runs_100_files_with_configuration_a(tmp_path, monkeypatch):
    archive = tmp_path / "input.zip"
    _write_input_zip(archive)
    source = {
        "commit": "0" * 40,
        "tree": "1" * 40,
        "branch": "test",
        "tracked_tree_clean_before_run": True,
    }
    monkeypatch.setattr(freeze, "git_source_state", lambda root: source)

    report = run_production_freeze(
        project_root=ROOT,
        input_zip=archive,
        output_dir=tmp_path / "output",
        zip_path=tmp_path / "output.zip",
        expected_input_sha256=sha256_file(archive),
        expected_source_commit="0" * 40,
    )

    assert report["status"] == "passed"
    assert report["batch"]["succeeded"] == 100
    assert report["batch"]["failed"] == 0
    assert report["production_config"]["selected_configuration"] == "A"
    assert report["production_config"]["overrides"] == []
    assert report["runtime"]["model_weights_loaded"] is False
    assert report["runtime"]["external_api_used"] is False


def test_freeze_evidence_static_validation_checks_tracked_hashes(tmp_path):
    commit = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    tree = subprocess.run(
        ("git", "rev-parse", "HEAD^{tree}"),
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    config_path = "configs/tuning/selected_thresholds.json"
    evidence = {
        "schema_version": FREEZE_EVIDENCE_SCHEMA,
        "story": "US-012",
        "status": "completed",
        "source": {
            "commit": commit,
            "tree": tree,
            "tracked_tree_clean_before_run": True,
        },
        "input": {"sha256": "a" * 64},
        "production_config": {
            "path": config_path,
            "sha256": sha256_file(ROOT / config_path),
        },
        "tracked_artifacts": {
            "requirements": {
                "path": "requirements.txt",
                "sha256": sha256_file(ROOT / "requirements.txt"),
            }
        },
        "output": {
            "sha256": "b" * 64,
            "entry_bytes_manifest_sha256": "c" * 64,
            "canonical_entities_sha256": "d" * 64,
            "file_count": 100,
            "succeeded": 100,
            "failed": 0,
            "crash_rate": 0.0,
            "package_validated": True,
            "error_log_records": 0,
        },
        "reproduction": {
            "status": "passed",
            "comparisons": {"output_zip_sha256_match": True},
        },
        "data_governance": {
            "input_used_for_labels": False,
            "input_used_for_training": False,
            "input_used_for_threshold_tuning": False,
            "input_used_for_model_or_config_selection": False,
            "stress_used_for_tuning_or_selection": False,
        },
        "commands": [{"command": "pytest", "status": "passed", "exit_code": 0}],
    }
    evidence_path = tmp_path / "evidence.json"
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")

    report = validate_freeze_evidence(evidence_path, project_root=ROOT)

    assert report["passed"] is True
    evidence["tracked_artifacts"]["requirements"]["sha256"] = hashlib.sha256(
        b"tampered"
    ).hexdigest()
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    with pytest.raises(FreezeValidationError, match="requirements SHA-256"):
        validate_freeze_evidence(evidence_path, project_root=ROOT)
