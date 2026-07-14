"""Runtime constraint checks for local-only Clinical NLP inference."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


API_CREDENTIAL_NAMES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_GENAI_API_KEY",
    "GEMINI_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "COHERE_API_KEY",
    "MISTRAL_API_KEY",
    "TOGETHER_API_KEY",
    "GROQ_API_KEY",
)
HF_TOKEN = "HF_TOKEN"
MAX_PARAMETERS = 9_000_000_000
SOURCE_EXTENSIONS = {".py", ".json", ".yaml", ".yml", ".toml"}
NETWORK_PATTERNS = (
    r"\brequests\.",
    r"\bhttpx\.",
    r"\burllib\.request\b",
    r"\bsocket\.",
)


@dataclass(frozen=True)
class GuardIssue:
    code: str
    message: str
    path: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message, "path": self.path}


@dataclass(frozen=True)
class RuntimeGuardReport:
    passed: bool
    config_path: str
    max_parameters: int
    issues: tuple[GuardIssue, ...]
    warnings: tuple[GuardIssue, ...]
    models_checked: int
    stages_checked: int
    scanned_files: int
    environment_credentials_present: tuple[str, ...]
    hf_token_present: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "config_path": self.config_path,
            "max_parameters": self.max_parameters,
            "issues": [issue.to_dict() for issue in self.issues],
            "warnings": [warning.to_dict() for warning in self.warnings],
            "models_checked": self.models_checked,
            "stages_checked": self.stages_checked,
            "scanned_files": self.scanned_files,
            "environment_credentials_present": list(
                self.environment_credentials_present
            ),
            "hf_token_present": self.hf_token_present,
        }


def evaluate_runtime_constraints(
    config_path: str | Path = "configs/runtime_constraints.json",
    *,
    project_root: str | Path = ".",
    env: Mapping[str, str] | None = None,
) -> RuntimeGuardReport:
    """Evaluate the runtime compliance registry and pipeline source paths."""

    root = Path(project_root)
    config_file = root / config_path
    config = _read_config(config_file)
    runtime_env = os.environ if env is None else env
    issues: list[GuardIssue] = []
    warnings: list[GuardIssue] = []

    models = _as_list(config.get("models"))
    stages = _as_list(config.get("pipeline_stages"))
    _check_models(models, root, issues)
    _check_stages(stages, issues)
    scanned_files = _scan_source_paths(
        _as_list(config.get("scan_paths")),
        root,
        issues,
    )
    _check_weight_download_credentials(config, issues)
    _record_present_credentials(runtime_env, warnings)

    return RuntimeGuardReport(
        passed=not issues,
        config_path=str(config_file),
        max_parameters=MAX_PARAMETERS,
        issues=tuple(issues),
        warnings=tuple(warnings),
        models_checked=len(models),
        stages_checked=len(stages),
        scanned_files=scanned_files,
        environment_credentials_present=tuple(
            name for name in API_CREDENTIAL_NAMES if runtime_env.get(name)
        ),
        hf_token_present=bool(runtime_env.get(HF_TOKEN)),
    )


def _read_config(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: runtime constraint config must be a JSON object")
    return data


def _check_models(
    models: Sequence[Any],
    root: Path,
    issues: list[GuardIssue],
) -> None:
    for index, model in enumerate(models):
        path = f"models[{index}]"
        if not isinstance(model, Mapping):
            issues.append(GuardIssue("invalid_model", "model entry must be an object", path))
            continue

        for field in ("name", "model_name", "source", "local_path"):
            value = model.get(field)
            if not isinstance(value, str) or not value.strip():
                issues.append(
                    GuardIssue(
                        "missing_model_field",
                        f"model must include non-empty string {field}",
                        f"{path}.{field}",
                    )
                )

        parameter_count = model.get("parameter_count")
        if parameter_count in (None, ""):
            issues.append(
                GuardIssue(
                    "missing_model_field",
                    "model must include parameter_count",
                    f"{path}.parameter_count",
                )
            )
        if isinstance(parameter_count, bool) or not isinstance(parameter_count, (int, float)):
            issues.append(
                GuardIssue(
                    "invalid_parameter_count",
                    "parameter_count must be numeric",
                    f"{path}.parameter_count",
                )
            )
        elif parameter_count > MAX_PARAMETERS:
            issues.append(
                GuardIssue(
                    "model_too_large",
                    f"model parameter_count {parameter_count} exceeds {MAX_PARAMETERS}",
                    f"{path}.parameter_count",
                )
            )
        elif parameter_count < 0:
            issues.append(
                GuardIssue(
                    "invalid_parameter_count",
                    "parameter_count must be non-negative",
                    f"{path}.parameter_count",
                )
            )

        if "uses_external_api" not in model:
            issues.append(
                GuardIssue(
                    "missing_model_field",
                    "model must include uses_external_api",
                    f"{path}.uses_external_api",
                )
            )
        else:
            uses_external_api = model.get("uses_external_api")
            if not isinstance(uses_external_api, bool):
                issues.append(
                    GuardIssue(
                        "invalid_model_field",
                        "uses_external_api must be a boolean",
                        f"{path}.uses_external_api",
                    )
                )
            elif uses_external_api:
                issues.append(
                    GuardIssue(
                        "model_external_api_declared",
                        "registered model declares external API usage",
                        f"{path}.uses_external_api",
                    )
                )

        local_path = model.get("local_path")
        if isinstance(local_path, str) and local_path:
            resolved = root / local_path
            if not resolved.exists():
                issues.append(
                    GuardIssue(
                        "missing_model_path",
                        f"local_path does not exist: {local_path}",
                        f"{path}.local_path",
                    )
                )


def _check_stages(stages: Sequence[Any], issues: list[GuardIssue]) -> None:
    for index, stage in enumerate(stages):
        path = f"pipeline_stages[{index}]"
        if not isinstance(stage, Mapping):
            issues.append(GuardIssue("invalid_stage", "stage entry must be an object", path))
            continue

        name = stage.get("name")
        if not isinstance(name, str) or not name:
            issues.append(
                GuardIssue("missing_stage_name", "stage must include name", f"{path}.name")
            )

        implementation = stage.get("implementation")
        if not isinstance(implementation, str) or not implementation:
            issues.append(
                GuardIssue(
                    "missing_stage_field",
                    "stage must include implementation",
                    f"{path}.implementation",
                )
            )

        external_api = stage.get("external_api")
        if not isinstance(external_api, bool):
            issues.append(
                GuardIssue(
                    "invalid_stage_field",
                    "external_api must be a boolean",
                    f"{path}.external_api",
                )
            )
        elif external_api:
            issues.append(
                GuardIssue(
                    "external_api_declared",
                    "pipeline stage declares external API usage",
                    f"{path}.external_api",
                )
            )

        network_required = stage.get("network_required")
        if not isinstance(network_required, bool):
            issues.append(
                GuardIssue(
                    "invalid_stage_field",
                    "network_required must be a boolean",
                    f"{path}.network_required",
                )
            )
        elif network_required:
            issues.append(
                GuardIssue(
                    "network_required",
                    "normal inference must not require network access",
                    f"{path}.network_required",
                )
            )

        raw_credentials = stage.get("normal_inference_credentials")
        if not isinstance(raw_credentials, list):
            issues.append(
                GuardIssue(
                    "invalid_stage_field",
                    "normal_inference_credentials must be a list",
                    f"{path}.normal_inference_credentials",
                )
            )
            continue

        credentials = _string_list(raw_credentials)
        if len(credentials) != len(raw_credentials):
            issues.append(
                GuardIssue(
                    "invalid_stage_field",
                    "normal_inference_credentials entries must be strings",
                    f"{path}.normal_inference_credentials",
                )
            )
        for credential in credentials:
            if credential in API_CREDENTIAL_NAMES or credential == HF_TOKEN:
                issues.append(
                    GuardIssue(
                        "credential_required",
                        f"normal inference must not require credential {credential}",
                        f"{path}.normal_inference_credentials",
                    )
                )


def _scan_source_paths(
    scan_paths: Sequence[Any],
    root: Path,
    issues: list[GuardIssue],
) -> int:
    scanned = 0
    for raw_path in scan_paths:
        if not isinstance(raw_path, str) or not raw_path:
            issues.append(
                GuardIssue("invalid_scan_path", "scan path must be a non-empty string", "scan_paths")
            )
            continue
        resolved = root / raw_path
        if not resolved.exists():
            issues.append(
                GuardIssue("missing_scan_path", f"scan path does not exist: {raw_path}", raw_path)
            )
            continue
        files = [resolved] if resolved.is_file() else _iter_source_files(resolved)
        for file_path in files:
            scanned += 1
            _scan_source_file(file_path, root, issues)
    return scanned


def _iter_source_files(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SOURCE_EXTENSIONS
    )


def _scan_source_file(file_path: Path, root: Path, issues: list[GuardIssue]) -> None:
    try:
        text = file_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return

    display_path = str(file_path.relative_to(root))
    for credential in API_CREDENTIAL_NAMES:
        if credential in text:
            issues.append(
                GuardIssue(
                    "credential_reference",
                    f"pipeline source references external API credential {credential}",
                    display_path,
                )
            )
    if HF_TOKEN in text:
        issues.append(
            GuardIssue(
                "credential_reference",
                "pipeline source references HF_TOKEN during normal inference scan",
                display_path,
            )
        )
    for pattern in NETWORK_PATTERNS:
        if re.search(pattern, text):
            issues.append(
                GuardIssue(
                    "network_reference",
                    f"pipeline source matches network pattern {pattern}",
                    display_path,
                )
            )


def _check_weight_download_credentials(
    config: Mapping[str, Any],
    issues: list[GuardIssue],
) -> None:
    for credential in _string_list(config.get("weight_download_credentials")):
        if credential == HF_TOKEN:
            continue
        if credential in API_CREDENTIAL_NAMES:
            issues.append(
                GuardIssue(
                    "external_download_credential",
                    f"external API credential {credential} is not allowed for reproducible setup",
                    "weight_download_credentials",
                )
            )


def _record_present_credentials(
    env: Mapping[str, str],
    warnings: list[GuardIssue],
) -> None:
    for credential in API_CREDENTIAL_NAMES:
        if env.get(credential):
            warnings.append(
                GuardIssue(
                    "credential_env_present",
                    f"{credential} is present in the environment but not required by config",
                    "environment",
                )
            )
    if env.get(HF_TOKEN):
        warnings.append(
            GuardIssue(
                "hf_token_env_present",
                "HF_TOKEN is present in the environment but not required for normal inference",
                "environment",
            )
        )


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]
