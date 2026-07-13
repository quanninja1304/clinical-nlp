import json
from pathlib import Path

from clinical_nlp.reproducibility import (
    REHEARSAL_COMMANDS,
    validate_reproducibility_package,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_reproducibility_package_static_checks_pass():
    report = validate_reproducibility_package(PROJECT_ROOT)

    assert report["passed"], report["issues"]


def test_readme_documents_setup_inference_scoring_and_packaging():
    text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    for phrase in (
        "## Setup",
        "## Training Or Weight Loading",
        "python scripts/run_batch_inference.py",
        "python scripts/verify/run_official_score_simulator.py --fixture tests/fixtures/scoring",
        "python scripts/verify/check_submission_package.py output.zip --input-dir test/input",
        "python scripts/verify/check_reproducibility_package.py",
        "No model weights are required",
        "CPU-only",
    ):
        assert phrase in text


def test_requirements_are_pinned():
    lines = [
        line.strip()
        for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]

    assert lines
    assert all("==" in line for line in lines)
    assert "pytest==7.4.4" in lines


def test_manifest_records_required_data_model_and_commands():
    manifest = json.loads(
        (PROJECT_ROOT / "configs/reproducibility_manifest.json").read_text(encoding="utf-8")
    )

    assert manifest["model"]["parameter_count"] == 0
    assert manifest["model"]["weights_required"] is False
    assert manifest["model"]["normal_inference_network_required"] is False
    assert (PROJECT_ROOT / manifest["data"]["training_root"]).exists()
    assert (PROJECT_ROOT / manifest["data"]["terminology_root"]).exists()
    assert "runtime_guard" in manifest["commands"]
    assert "batch_inference" in manifest["commands"]


def test_rehearsal_commands_cover_guard_validator_scorer_and_batch():
    commands = [" ".join(command) for command in REHEARSAL_COMMANDS]

    assert any("check_runtime_constraints.py" in command for command in commands)
    assert any("check_submission_package.py --dry-run" in command for command in commands)
    assert any("run_official_score_simulator.py" in command for command in commands)
    assert any("error_analysis_report.py" in command for command in commands)

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "scripts/run_batch_inference.py" in readme
    assert "scripts/verify/error_analysis_report.py" in readme
