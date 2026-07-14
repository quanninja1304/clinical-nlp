"""Static checks for the reproducibility package."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


MAX_MODEL_PARAMETERS = 9_000_000_000
REQUIRED_MODEL_ROLES = {"fallback_ablation_baseline", "neural_ner"}
REQUIRED_EXTRACTION_MODES = {"rule", "neural", "rule_neural_hybrid"}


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

    model_config = manifest.get("model", {})
    required_paths = {
        "source.package_root": manifest.get("source", {}).get("package_root"),
        "source.batch_cli": manifest.get("source", {}).get("batch_cli"),
        "data.training_root": manifest.get("data", {}).get("training_root"),
        "data.terminology_root": manifest.get("data", {}).get("terminology_root"),
        "model.registry": model_config.get("registry"),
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

    entries = model_config.get("entries")
    if not isinstance(entries, list) or not entries:
        issues.append("reproducibility manifest model.entries must be a non-empty list")
        entries = []

    roles: set[str] = set()
    weights_required: dict[str, bool] = {}
    for index, entry in enumerate(entries):
        label = f"model.entries[{index}]"
        if not isinstance(entry, dict):
            issues.append(f"reproducibility manifest {label} must be an object")
            continue

        for field in ("role", "name", "model_name", "source", "local_path"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                issues.append(f"reproducibility manifest missing {label}.{field}")

        role = entry.get("role")
        if isinstance(role, str) and role:
            roles.add(role)

        local_path = entry.get("local_path")
        if isinstance(local_path, str) and local_path and not (root / local_path).exists():
            issues.append(
                f"reproducibility manifest path does not exist: {label}.local_path={local_path}"
            )
            missing_paths.append(f"{label}.local_path")

        metadata_path = entry.get("metadata_path")
        if metadata_path is not None and (
            not isinstance(metadata_path, str)
            or not metadata_path
            or not (root / metadata_path).is_file()
        ):
            issues.append(
                f"reproducibility manifest path does not exist: "
                f"{label}.metadata_path={metadata_path}"
            )
            missing_paths.append(f"{label}.metadata_path")

        parameter_count = entry.get("parameter_count")
        if (
            isinstance(parameter_count, bool)
            or not isinstance(parameter_count, (int, float))
            or parameter_count < 0
            or parameter_count > MAX_MODEL_PARAMETERS
        ):
            issues.append(
                f"reproducibility manifest {label}.parameter_count must be between "
                f"0 and {MAX_MODEL_PARAMETERS}"
            )

        if entry.get("uses_external_api") is not False:
            issues.append(
                f"reproducibility manifest {label}.uses_external_api must be false"
            )

        if not isinstance(entry.get("weights_required"), bool):
            issues.append(
                f"reproducibility manifest {label}.weights_required must be a boolean"
            )
        elif isinstance(role, str):
            weights_required[role] = entry["weights_required"]

        if entry.get("weights_committed") is not False:
            issues.append(
                f"reproducibility manifest {label}.weights_committed must be false"
            )

    missing_roles = sorted(REQUIRED_MODEL_ROLES - roles)
    if missing_roles:
        issues.append(
            "reproducibility manifest missing model roles: " + ", ".join(missing_roles)
        )
    if weights_required.get("fallback_ablation_baseline") is not False:
        issues.append("rule fallback/ablation baseline must not require model weights")
    if weights_required.get("neural_ner") is not True:
        issues.append("neural_ner must document weights_required=true")

    if model_config.get("normal_inference_network_required") is not False:
        issues.append("normal neural inference must document network_required=false")

    active_mode = model_config.get("active_extraction_mode")
    if active_mode != "rule":
        issues.append("reproducibility manifest active extraction mode must be rule")
    if model_config.get("active_extraction_implementation") != (
        "clinical_nlp.extraction.rule_based"
    ):
        issues.append(
            "reproducibility manifest active extraction implementation must be rule-based"
        )

    supported_modes = model_config.get("supported_extraction_modes")
    if not isinstance(supported_modes, list) or set(supported_modes) != (
        REQUIRED_EXTRACTION_MODES
    ):
        issues.append(
            "reproducibility manifest must support rule, neural, and "
            "rule_neural_hybrid extraction modes"
        )

    mode_implementations = model_config.get("mode_implementations")
    expected_implementations = {
        "rule": "clinical_nlp.extraction.rule_based",
        "neural": "clinical_nlp.extraction.neural",
        "rule_neural_hybrid": "clinical_nlp.extraction.hybrid",
    }
    if mode_implementations != expected_implementations:
        issues.append("reproducibility manifest extraction mode implementations are incomplete")

    benchmark_decision = model_config.get("benchmark_decision")
    if not isinstance(benchmark_decision, dict):
        issues.append("reproducibility manifest missing benchmark_decision")
    else:
        scores = benchmark_decision.get("scores")
        if benchmark_decision.get("selected_mode") != active_mode:
            issues.append("benchmark selected_mode must match active extraction mode")
        if benchmark_decision.get("neural_underperforms_rule") is not True:
            issues.append("benchmark must record that neural underperforms rule")
        if not isinstance(scores, dict) or set(scores) != REQUIRED_EXTRACTION_MODES:
            issues.append("benchmark must record text_score for all extraction modes")
        elif any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in scores.values()
        ):
            issues.append("benchmark text_score values must be numeric")
        elif scores["rule"] < max(scores.values()):
            issues.append("active rule mode must have the best benchmark text_score")

    required_commands = {
        "train_ner",
        "eval_rule_ner",
        "eval_neural_ner",
        "eval_hybrid_ner",
        "benchmark_ner_ablation",
        "runtime_guard",
    }
    commands = manifest.get("commands", {})
    missing_commands = sorted(
        command
        for command in required_commands
        if not isinstance(commands.get(command), str) or not commands[command].strip()
    )
    if missing_commands:
        issues.append(
            "reproducibility manifest missing commands: " + ", ".join(missing_commands)
        )

    return {
        "path": str(manifest_path),
        "missing_paths": missing_paths,
        "model_count": len(entries),
        "model_roles": sorted(roles),
        "weights_required": weights_required,
        "missing_commands": missing_commands,
    }


def _read_text(path: Path, issues: list[str]) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        issues.append(f"{path}: cannot read file: {exc}")
        return ""
