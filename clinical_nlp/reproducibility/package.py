"""Static checks for the reproducibility package."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REQUIRED_README_PHRASES = (
    "## Setup",
    "## Data And Model Locations",
    "## Training Or Weight Loading",
    "## Inference",
    "## Scoring And Diagnostics",
    "## Packaging And Validation",
    "## Known Limitations",
    "## Hardware Assumptions",
    "python -m pip install -r requirements.txt",
    "python scripts/run_batch_inference.py",
    "python scripts/verify/run_official_score_simulator.py --fixture tests/fixtures/scoring",
    "python scripts/verify/check_submission_package.py output.zip --input-dir test/input",
    "python scripts/verify/check_runtime_constraints.py",
    "python scripts/verify/check_reproducibility_package.py",
)

REHEARSAL_COMMANDS = (
    ("python", "scripts/verify/check_runtime_constraints.py"),
    ("python", "scripts/verify/check_submission_package.py", "--dry-run"),
    (
        "python",
        "scripts/verify/run_official_score_simulator.py",
        "--fixture",
        "tests/fixtures/scoring",
    ),
    ("python", "scripts/verify/error_analysis_report.py"),
)


def validate_reproducibility_package(
    project_root: str | Path = ".",
) -> dict[str, Any]:
    root = Path(project_root)
    issues: list[str] = []
    checks: dict[str, Any] = {}

    readme_text = _read_text(root / "README.md", issues)
    checks["readme"] = _check_readme(readme_text, issues)
    checks["requirements"] = _check_requirements(root / "requirements.txt", issues)
    checks["environment"] = _check_environment(root / "environment.yml", issues)
    checks["manifest"] = _check_manifest(root, issues)
    checks["rehearsal_commands"] = [" ".join(command) for command in REHEARSAL_COMMANDS]

    return {
        "passed": not issues,
        "issues": issues,
        "checks": checks,
    }


def _check_readme(text: str, issues: list[str]) -> dict[str, Any]:
    missing = [phrase for phrase in REQUIRED_README_PHRASES if phrase not in text]
    for phrase in missing:
        issues.append(f"README.md missing required phrase: {phrase}")
    return {"missing": missing, "required_count": len(REQUIRED_README_PHRASES)}


def _check_requirements(path: Path, issues: list[str]) -> dict[str, Any]:
    text = _read_text(path, issues)
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    unpinned = [
        line
        for line in lines
        if "==" not in line and not line.startswith("-r ")
    ]
    for line in unpinned:
        issues.append(f"requirements.txt dependency is not pinned with ==: {line}")
    if not any(line.startswith("pytest==") for line in lines):
        issues.append("requirements.txt must pin pytest")
    return {"dependency_count": len(lines), "unpinned": unpinned}


def _check_environment(path: Path, issues: list[str]) -> dict[str, Any]:
    text = _read_text(path, issues)
    if "python=3.12.3" not in text:
        issues.append("environment.yml must pin python=3.12.3")
    if "-r requirements.txt" not in text:
        issues.append("environment.yml must install requirements.txt")
    return {"references_requirements": "-r requirements.txt" in text}


def _check_manifest(root: Path, issues: list[str]) -> dict[str, Any]:
    manifest_path = root / "configs" / "reproducibility_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        issues.append(f"{manifest_path}: cannot read manifest: {exc}")
        return {}

    required_paths = {
        "source.package_root": manifest.get("source", {}).get("package_root"),
        "source.batch_cli": manifest.get("source", {}).get("batch_cli"),
        "data.training_root": manifest.get("data", {}).get("training_root"),
        "data.terminology_root": manifest.get("data", {}).get("terminology_root"),
        "model.registry": manifest.get("model", {}).get("registry"),
        "model.local_path": manifest.get("model", {}).get("local_path"),
        "thresholds.selected": manifest.get("thresholds", {}).get("selected"),
        "python.requirements": manifest.get("python", {}).get("requirements"),
        "python.conda_environment": manifest.get("python", {}).get("conda_environment"),
    }
    missing_paths = []
    for label, relative_path in required_paths.items():
        if not relative_path:
            issues.append(f"reproducibility manifest missing {label}")
            missing_paths.append(label)
            continue
        if not (root / str(relative_path)).exists():
            issues.append(f"reproducibility manifest path does not exist: {label}={relative_path}")
            missing_paths.append(label)

    if manifest.get("model", {}).get("parameter_count") != 0:
        issues.append("reproducibility manifest must record zero-parameter rule baseline")
    if manifest.get("model", {}).get("weights_required") is not False:
        issues.append("reproducibility manifest must record weights_required=false")

    return {
        "path": str(manifest_path),
        "missing_paths": missing_paths,
        "weights_required": manifest.get("model", {}).get("weights_required"),
    }


def _read_text(path: Path, issues: list[str]) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        issues.append(f"{path}: cannot read file: {exc}")
        return ""
