"""Strict loader for the single versioned production pipeline configuration.

The selected US-016 configuration deliberately lives in the historical
``selected_thresholds.json`` file.  Keeping one canonical file avoids drift
between threshold calibration and batch-runtime defaults while retaining the
US-010/US-015/US-017 evidence fields already consumed by reports.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from clinical_nlp.linking.candidate_set import (
    DIAGNOSIS,
    MEDICATION,
    LinkerConfig,
)
from clinical_nlp.linking.cross_encoder import CrossEncoderSelectionConfig
from clinical_nlp.terminology import ICD10, RXNORM
from clinical_nlp.validation.official_schema import OFFICIAL_ENTITY_TYPES


PRODUCTION_CONFIG_SCHEMA_VERSION = "clinical-nlp-production-config-v1"
MAX_LOCAL_MODEL_PARAMETERS = 9_000_000_000
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRODUCTION_CONFIG_PATH = (
    _REPO_ROOT / "configs" / "tuning" / "selected_thresholds.json"
)

_EXTRACTION_METHODS = ("rule", "neural", "rule_neural_hybrid")
_ASSERTION_METHODS = ("rule", "llm", "gated_llm")
_CANDIDATE_METHODS = ("alias", "embedding", "combined", "cross_encoder")
_RETRIEVAL_METHODS = ("alias", "embedding", "combined")
_DEV_SPLIT = Path("data/training/splits/dev.jsonl")


class ProductionConfigError(ValueError):
    """Raised when the canonical production configuration is unsafe or invalid."""


@dataclass(frozen=True)
class RuntimePolicy:
    """Network and credential policy applied to normal inference."""

    uses_external_api: bool
    network_required: bool
    normal_inference_credentials: tuple[str, ...]


@dataclass(frozen=True)
class LocalModelConfig:
    """Pinned provenance and local path for an optional self-hosted model."""

    model_name: str
    parameter_count: int
    source: str
    source_url: str
    license: str
    revision: str
    local_path: Path
    uses_external_api: bool
    network_required: bool
    active: bool


@dataclass(frozen=True)
class ExtractionProductionConfig:
    """Selected extraction mode and reproducible neural-ablation mechanics."""

    method: str
    supported_methods: tuple[str, ...]
    neural_confidence_thresholds: Mapping[str, float]
    threshold_application: str
    device: str
    max_length: int
    stride: int
    batch_size: int
    neural_model: LocalModelConfig

    @property
    def neural_confidence_threshold(self) -> float:
        """Return a permissive legacy global threshold before per-type filtering."""

        return min(self.neural_confidence_thresholds.values())


@dataclass(frozen=True)
class AssertionProductionConfig:
    """Selected assertion mode and optional local-LLM fallback settings."""

    method: str
    supported_methods: tuple[str, ...]
    llm_confidence_threshold: float
    threshold_application: str
    invalid_response_action: str
    device: str
    max_input_tokens: int
    max_new_tokens: int
    llm_model: LocalModelConfig


@dataclass(frozen=True)
class CandidateTypeProductionConfig:
    """Calibrated retrieval and selection values for one terminology."""

    entity_type: str
    terminology: str
    selected_retrieval_method: str
    supported_retrieval_methods: tuple[str, ...]
    threshold: float
    max_candidates: int
    retrieval_threshold: float
    embedding_top_k: int
    embedding_threshold: float
    embedding_retrieval_threshold: float
    cross_encoder_threshold: float

    def to_linker_config(self) -> LinkerConfig:
        return LinkerConfig(
            terminology=self.terminology,
            threshold=self.threshold,
            max_candidates=self.max_candidates,
            retrieval_threshold=self.retrieval_threshold,
            embedding_top_k=self.embedding_top_k,
            embedding_threshold=self.embedding_threshold,
            embedding_retrieval_threshold=self.embedding_retrieval_threshold,
        )


@dataclass(frozen=True)
class CandidateProductionConfig:
    """Selected linker plus inactive embedding/cross-encoder ablation settings."""

    method: str
    supported_methods: tuple[str, ...]
    active_reranker: str
    cross_encoder_pool_method: str
    embedding_device: str
    cross_encoder_device: str
    cross_encoder_batch_size: int
    cross_encoder_max_length: int
    diagnosis: CandidateTypeProductionConfig
    medication: CandidateTypeProductionConfig
    embedding_model: LocalModelConfig
    embedding_index_paths: Mapping[str, Path]
    cross_encoder_model: LocalModelConfig


@dataclass(frozen=True)
class ProductionPipelineConfig:
    """Immutable, validated view of the selected production configuration."""

    schema_version: str
    config_version: str
    config_id: str
    status: str
    selected_configuration: str
    tuned_on: Path
    official_test_usage: str
    stress_evaluation_usage: str
    runtime_policy: RuntimePolicy
    extraction: ExtractionProductionConfig
    assertion: AssertionProductionConfig
    candidate: CandidateProductionConfig
    source_path: Path

    @property
    def source_path_repo_relative(self) -> Path:
        """Render the canonical file relative to the repository when possible."""

        try:
            return self.source_path.relative_to(_REPO_ROOT)
        except ValueError:
            return self.source_path

    @property
    def candidate_linking(self) -> CandidateProductionConfig:
        """Compatibility alias matching the JSON section name."""

        return self.candidate

    def linker_configs(self) -> Mapping[str, LinkerConfig]:
        """Create candidate-linker settings keyed by official entity type."""

        return MappingProxyType(
            {
                DIAGNOSIS: self.candidate.diagnosis.to_linker_config(),
                MEDICATION: self.candidate.medication.to_linker_config(),
            }
        )

    def cross_encoder_configs(
        self,
    ) -> Mapping[str, CrossEncoderSelectionConfig]:
        """Create inactive lab reranker settings keyed by terminology."""

        return MappingProxyType(
            {
                ICD10: CrossEncoderSelectionConfig(
                    score_threshold=self.candidate.diagnosis.cross_encoder_threshold,
                    max_candidates=self.candidate.diagnosis.max_candidates,
                ),
                RXNORM: CrossEncoderSelectionConfig(
                    score_threshold=self.candidate.medication.cross_encoder_threshold,
                    max_candidates=self.candidate.medication.max_candidates,
                ),
            }
        )


def production_config_sha256(
    path: str | Path = DEFAULT_PRODUCTION_CONFIG_PATH,
) -> str:
    """Return the content digest used to bind reports to an exact config file."""

    config_path = _resolved_path(path)
    try:
        return hashlib.sha256(config_path.read_bytes()).hexdigest()
    except OSError as exc:
        raise ProductionConfigError(
            f"cannot read production config for hashing: {config_path}: {exc}"
        ) from exc


def load_production_config(
    path: str | Path = DEFAULT_PRODUCTION_CONFIG_PATH,
) -> ProductionPipelineConfig:
    """Load and validate the one local-only US-016 production configuration."""

    config_path = _resolved_path(path)
    payload = _read_json_object(config_path)
    _expect_exact_keys(
        payload,
        {
            "schema_version",
            "config_version",
            "config_id",
            "status",
            "selected_configuration",
            "tuned_on",
            "official_test_usage",
            "stress_evaluation_usage",
            "selection_policy",
            "runtime_policy",
            "pareto_selection",
            "extraction",
            "assertion",
            "candidate_linking",
            "type_thresholds",
        },
        "$",
    )

    schema_version = _string(payload["schema_version"], "$.schema_version")
    if schema_version != PRODUCTION_CONFIG_SCHEMA_VERSION:
        raise ProductionConfigError(
            f"$.schema_version: expected {PRODUCTION_CONFIG_SCHEMA_VERSION!r}"
        )
    config_version = _string(payload["config_version"], "$.config_version")
    if config_version != "1.0.0":
        raise ProductionConfigError("$.config_version: unsupported config version")
    config_id = _string(payload["config_id"], "$.config_id")
    status = _enum(payload["status"], ("selected",), "$.status")
    selected_configuration = _enum(
        payload["selected_configuration"], ("A", "B", "C"), "$.selected_configuration"
    )
    tuned_on = _safe_local_path(payload["tuned_on"], "$.tuned_on")
    if tuned_on != _DEV_SPLIT:
        raise ProductionConfigError(
            "$.tuned_on: production selection must use the internal dev split only"
        )
    official_test_usage = _enum(
        payload["official_test_usage"], ("forbidden",), "$.official_test_usage"
    )
    stress_usage = _enum(
        payload["stress_evaluation_usage"],
        ("diagnostic_only_not_tuning_or_selection",),
        "$.stress_evaluation_usage",
    )
    _string(payload["selection_policy"], "$.selection_policy")

    runtime_policy = _parse_runtime_policy(payload["runtime_policy"])
    _validate_pareto_selection(payload["pareto_selection"], selected_configuration)
    extraction = _parse_extraction(payload["extraction"])
    assertion = _parse_assertion(payload["assertion"])
    candidate = _parse_candidate(payload["candidate_linking"])
    _validate_legacy_type_thresholds(payload["type_thresholds"])

    if selected_configuration != "A":
        raise ProductionConfigError(
            "$.selected_configuration: this version selects only configuration A"
        )
    if (extraction.method, assertion.method, candidate.method) != (
        "rule",
        "rule",
        "alias",
    ):
        raise ProductionConfigError(
            "configuration A must select rule extraction, rule assertions, and alias linking"
        )
    if candidate.active_reranker != "none":
        raise ProductionConfigError(
            "configuration A must not activate a candidate reranker"
        )
    if extraction.neural_model.active or assertion.llm_model.active:
        raise ProductionConfigError(
            "configuration A cannot activate neural extraction or the assertion LLM"
        )
    if candidate.embedding_model.active or candidate.cross_encoder_model.active:
        raise ProductionConfigError(
            "configuration A cannot activate embedding or cross-encoder models"
        )

    return ProductionPipelineConfig(
        schema_version=schema_version,
        config_version=config_version,
        config_id=config_id,
        status=status,
        selected_configuration=selected_configuration,
        tuned_on=tuned_on,
        official_test_usage=official_test_usage,
        stress_evaluation_usage=stress_usage,
        runtime_policy=runtime_policy,
        extraction=extraction,
        assertion=assertion,
        candidate=candidate,
        source_path=config_path,
    )


def _parse_runtime_policy(value: Any) -> RuntimePolicy:
    obj = _object(value, "$.runtime_policy")
    _expect_exact_keys(
        obj,
        {"uses_external_api", "network_required", "normal_inference_credentials"},
        "$.runtime_policy",
    )
    uses_external_api = _boolean(
        obj["uses_external_api"], "$.runtime_policy.uses_external_api"
    )
    network_required = _boolean(
        obj["network_required"], "$.runtime_policy.network_required"
    )
    credentials = _string_sequence(
        obj["normal_inference_credentials"],
        "$.runtime_policy.normal_inference_credentials",
    )
    if uses_external_api or network_required or credentials:
        raise ProductionConfigError(
            "$.runtime_policy: normal inference must be local, offline, and credential-free"
        )
    return RuntimePolicy(uses_external_api, network_required, credentials)


def _validate_pareto_selection(value: Any, selected_configuration: str) -> None:
    obj = _object(value, "$.pareto_selection")
    _expect_exact_keys(
        obj,
        {
            "evaluated_configurations",
            "selected_configuration",
            "selection_evidence",
            "stress_used_for_selection",
            "decision",
        },
        "$.pareto_selection",
    )
    evaluated = _string_sequence(
        obj["evaluated_configurations"], "$.pareto_selection.evaluated_configurations"
    )
    if evaluated != ("A", "B", "C"):
        raise ProductionConfigError(
            "$.pareto_selection.evaluated_configurations: expected A, B, C"
        )
    nested_selected = _enum(
        obj["selected_configuration"],
        ("A", "B", "C"),
        "$.pareto_selection.selected_configuration",
    )
    if nested_selected != selected_configuration:
        raise ProductionConfigError(
            "$.pareto_selection.selected_configuration: does not match top-level selection"
        )
    _safe_local_path(
        obj["selection_evidence"], "$.pareto_selection.selection_evidence"
    )
    if _boolean(
        obj["stress_used_for_selection"], "$.pareto_selection.stress_used_for_selection"
    ):
        raise ProductionConfigError(
            "$.pareto_selection.stress_used_for_selection: stress data is diagnostic only"
        )
    _string(obj["decision"], "$.pareto_selection.decision")


def _parse_extraction(value: Any) -> ExtractionProductionConfig:
    obj = _object(value, "$.extraction")
    _expect_exact_keys(
        obj,
        {
            "method",
            "supported_methods",
            "neural_confidence_thresholds",
            "threshold_application",
            "device",
            "max_length",
            "stride",
            "batch_size",
            "neural_model",
        },
        "$.extraction",
    )
    method = _enum(obj["method"], _EXTRACTION_METHODS, "$.extraction.method")
    supported = _required_enum_sequence(
        obj["supported_methods"], _EXTRACTION_METHODS, "$.extraction.supported_methods"
    )
    thresholds_obj = _object(
        obj["neural_confidence_thresholds"],
        "$.extraction.neural_confidence_thresholds",
    )
    if set(thresholds_obj) != set(OFFICIAL_ENTITY_TYPES) or len(thresholds_obj) != 5:
        raise ProductionConfigError(
            "$.extraction.neural_confidence_thresholds: must contain exactly the five "
            "official entity types"
        )
    thresholds = MappingProxyType(
        {
            entity_type: _unit_float(
                thresholds_obj[entity_type],
                f"$.extraction.neural_confidence_thresholds.{entity_type}",
            )
            for entity_type in OFFICIAL_ENTITY_TYPES
        }
    )
    threshold_application = _enum(
        obj["threshold_application"],
        ("inactive_when_method_rule", "active"),
        "$.extraction.threshold_application",
    )
    device = _enum(obj["device"], ("cpu", "cuda"), "$.extraction.device")
    max_length = _positive_int(obj["max_length"], "$.extraction.max_length")
    stride = _nonnegative_int(obj["stride"], "$.extraction.stride")
    if max_length < 3 or stride >= max_length:
        raise ProductionConfigError(
            "$.extraction: max_length must be at least 3 and stride smaller than max_length"
        )
    batch_size = _positive_int(obj["batch_size"], "$.extraction.batch_size")
    neural_model = _parse_local_model(obj["neural_model"], "$.extraction.neural_model")
    return ExtractionProductionConfig(
        method,
        supported,
        thresholds,
        threshold_application,
        device,
        max_length,
        stride,
        batch_size,
        neural_model,
    )


def _parse_assertion(value: Any) -> AssertionProductionConfig:
    obj = _object(value, "$.assertion")
    _expect_exact_keys(
        obj,
        {
            "method",
            "supported_methods",
            "llm_confidence_threshold",
            "threshold_application",
            "invalid_response_action",
            "device",
            "max_input_tokens",
            "max_new_tokens",
            "llm_model",
        },
        "$.assertion",
    )
    method = _enum(obj["method"], _ASSERTION_METHODS, "$.assertion.method")
    supported = _required_enum_sequence(
        obj["supported_methods"], _ASSERTION_METHODS, "$.assertion.supported_methods"
    )
    threshold = _unit_float(
        obj["llm_confidence_threshold"], "$.assertion.llm_confidence_threshold"
    )
    threshold_application = _enum(
        obj["threshold_application"],
        ("inactive_when_method_rule", "active"),
        "$.assertion.threshold_application",
    )
    invalid_action = _enum(
        obj["invalid_response_action"],
        ("atomic_rule_baseline_fallback",),
        "$.assertion.invalid_response_action",
    )
    device = _enum(obj["device"], ("cpu", "cuda"), "$.assertion.device")
    max_input_tokens = _positive_int(
        obj["max_input_tokens"], "$.assertion.max_input_tokens"
    )
    max_new_tokens = _positive_int(
        obj["max_new_tokens"], "$.assertion.max_new_tokens"
    )
    model = _parse_local_model(obj["llm_model"], "$.assertion.llm_model")
    return AssertionProductionConfig(
        method,
        supported,
        threshold,
        threshold_application,
        invalid_action,
        device,
        max_input_tokens,
        max_new_tokens,
        model,
    )


def _parse_candidate(value: Any) -> CandidateProductionConfig:
    obj = _object(value, "$.candidate_linking")
    _expect_exact_keys(
        obj,
        {
            "method",
            "supported_methods",
            "active_reranker",
            "cross_encoder_pool_method",
            "embedding_device",
            "cross_encoder_device",
            "cross_encoder_batch_size",
            "cross_encoder_max_length",
            "diagnosis",
            "medication",
            "embedding_model",
            "embedding_index_paths",
            "cross_encoder_model",
            "us015_method_ablation",
            "us017_cross_encoder",
        },
        "$.candidate_linking",
    )
    method = _enum(obj["method"], _CANDIDATE_METHODS, "$.candidate_linking.method")
    supported = _required_enum_sequence(
        obj["supported_methods"], _CANDIDATE_METHODS, "$.candidate_linking.supported_methods"
    )
    active_reranker = _enum(
        obj["active_reranker"], ("none", "cross_encoder"), "$.candidate_linking.active_reranker"
    )
    pool_method = _enum(
        obj["cross_encoder_pool_method"],
        _RETRIEVAL_METHODS,
        "$.candidate_linking.cross_encoder_pool_method",
    )
    embedding_device = _enum(
        obj["embedding_device"], ("cpu", "cuda"), "$.candidate_linking.embedding_device"
    )
    cross_device = _enum(
        obj["cross_encoder_device"],
        ("cpu", "cuda"),
        "$.candidate_linking.cross_encoder_device",
    )
    cross_batch = _positive_int(
        obj["cross_encoder_batch_size"], "$.candidate_linking.cross_encoder_batch_size"
    )
    cross_length = _positive_int(
        obj["cross_encoder_max_length"], "$.candidate_linking.cross_encoder_max_length"
    )
    diagnosis = _parse_candidate_type(
        obj["diagnosis"],
        "$.candidate_linking.diagnosis",
        expected_entity_type=DIAGNOSIS,
        expected_terminology=ICD10,
    )
    medication = _parse_candidate_type(
        obj["medication"],
        "$.candidate_linking.medication",
        expected_entity_type=MEDICATION,
        expected_terminology=RXNORM,
    )
    if diagnosis.selected_retrieval_method != method or medication.selected_retrieval_method != method:
        raise ProductionConfigError(
            "$.candidate_linking: per-type selected retrieval methods must match method"
        )
    embedding_model = _parse_local_model(
        obj["embedding_model"], "$.candidate_linking.embedding_model"
    )
    index_obj = _object(
        obj["embedding_index_paths"], "$.candidate_linking.embedding_index_paths"
    )
    _expect_exact_keys(index_obj, {ICD10, RXNORM}, "$.candidate_linking.embedding_index_paths")
    index_paths = MappingProxyType(
        {
            terminology: _safe_local_path(
                index_obj[terminology],
                f"$.candidate_linking.embedding_index_paths.{terminology}",
            )
            for terminology in (ICD10, RXNORM)
        }
    )
    cross_model = _parse_local_model(
        obj["cross_encoder_model"], "$.candidate_linking.cross_encoder_model"
    )
    _validate_us015_history(obj["us015_method_ablation"])
    _validate_us017_history(obj["us017_cross_encoder"], diagnosis, medication)
    return CandidateProductionConfig(
        method,
        supported,
        active_reranker,
        pool_method,
        embedding_device,
        cross_device,
        cross_batch,
        cross_length,
        diagnosis,
        medication,
        embedding_model,
        index_paths,
        cross_model,
    )


def _parse_candidate_type(
    value: Any,
    location: str,
    *,
    expected_entity_type: str,
    expected_terminology: str,
) -> CandidateTypeProductionConfig:
    obj = _object(value, location)
    _expect_exact_keys(
        obj,
        {
            "entity_type",
            "terminology",
            "selected_retrieval_method",
            "supported_retrieval_methods",
            "threshold",
            "max_candidates",
            "retrieval_threshold",
            "embedding_top_k",
            "embedding_threshold",
            "embedding_retrieval_threshold",
            "cross_encoder_threshold",
        },
        location,
    )
    entity_type = _string(obj["entity_type"], f"{location}.entity_type")
    terminology = _string(obj["terminology"], f"{location}.terminology")
    if entity_type != expected_entity_type or terminology != expected_terminology:
        raise ProductionConfigError(
            f"{location}: expected {expected_entity_type}/{expected_terminology} mapping"
        )
    selected_method = _enum(
        obj["selected_retrieval_method"],
        _RETRIEVAL_METHODS,
        f"{location}.selected_retrieval_method",
    )
    supported = _required_enum_sequence(
        obj["supported_retrieval_methods"],
        _RETRIEVAL_METHODS,
        f"{location}.supported_retrieval_methods",
    )
    return CandidateTypeProductionConfig(
        entity_type=entity_type,
        terminology=terminology,
        selected_retrieval_method=selected_method,
        supported_retrieval_methods=supported,
        threshold=_unit_float(obj["threshold"], f"{location}.threshold"),
        max_candidates=_positive_int(
            obj["max_candidates"], f"{location}.max_candidates"
        ),
        retrieval_threshold=_unit_float(
            obj["retrieval_threshold"], f"{location}.retrieval_threshold"
        ),
        embedding_top_k=_positive_int(
            obj["embedding_top_k"], f"{location}.embedding_top_k"
        ),
        embedding_threshold=_unit_float(
            obj["embedding_threshold"], f"{location}.embedding_threshold"
        ),
        embedding_retrieval_threshold=_unit_float(
            obj["embedding_retrieval_threshold"],
            f"{location}.embedding_retrieval_threshold",
        ),
        cross_encoder_threshold=_unit_float(
            obj["cross_encoder_threshold"], f"{location}.cross_encoder_threshold"
        ),
    )


def _parse_local_model(value: Any, location: str) -> LocalModelConfig:
    obj = _object(value, location)
    _expect_exact_keys(
        obj,
        {
            "model_name",
            "parameter_count",
            "source",
            "source_url",
            "license",
            "revision",
            "local_path",
            "uses_external_api",
            "network_required",
            "active",
        },
        location,
    )
    parameter_count = _nonnegative_int(
        obj["parameter_count"], f"{location}.parameter_count"
    )
    if parameter_count > MAX_LOCAL_MODEL_PARAMETERS:
        raise ProductionConfigError(
            f"{location}.parameter_count: exceeds the 9B runtime ceiling"
        )
    uses_external_api = _boolean(
        obj["uses_external_api"], f"{location}.uses_external_api"
    )
    network_required = _boolean(
        obj["network_required"], f"{location}.network_required"
    )
    if uses_external_api or network_required:
        raise ProductionConfigError(
            f"{location}: configured models must be self-hosted and offline"
        )
    return LocalModelConfig(
        model_name=_string(obj["model_name"], f"{location}.model_name"),
        parameter_count=parameter_count,
        source=_string(obj["source"], f"{location}.source"),
        source_url=_string(obj["source_url"], f"{location}.source_url"),
        license=_string(obj["license"], f"{location}.license"),
        revision=_string(obj["revision"], f"{location}.revision"),
        local_path=_safe_local_path(obj["local_path"], f"{location}.local_path"),
        uses_external_api=uses_external_api,
        network_required=network_required,
        active=_boolean(obj["active"], f"{location}.active"),
    )


def _validate_us015_history(value: Any) -> None:
    obj = _object(value, "$.candidate_linking.us015_method_ablation")
    if obj.get("official_test_usage") != "forbidden":
        raise ProductionConfigError(
            "$.candidate_linking.us015_method_ablation.official_test_usage: expected forbidden"
        )
    decision = _object(
        obj.get("decision"), "$.candidate_linking.us015_method_ablation.decision"
    )
    if decision.get(ICD10) != "alias" or decision.get(RXNORM) != "alias":
        raise ProductionConfigError(
            "$.candidate_linking.us015_method_ablation.decision: historical decision drift"
        )


def _validate_us017_history(
    value: Any,
    diagnosis: CandidateTypeProductionConfig,
    medication: CandidateTypeProductionConfig,
) -> None:
    obj = _object(value, "$.candidate_linking.us017_cross_encoder")
    if obj.get("official_test_usage") != "forbidden":
        raise ProductionConfigError(
            "$.candidate_linking.us017_cross_encoder.official_test_usage: expected forbidden"
        )
    selected = _object(
        obj.get("selected"), "$.candidate_linking.us017_cross_encoder.selected"
    )
    expected = {
        ICD10: diagnosis,
        RXNORM: medication,
    }
    for terminology, type_config in expected.items():
        entry = _object(
            selected.get(terminology),
            f"$.candidate_linking.us017_cross_encoder.selected.{terminology}",
        )
        threshold = _unit_float(
            entry.get("threshold"),
            f"$.candidate_linking.us017_cross_encoder.selected.{terminology}.threshold",
        )
        max_candidates = _positive_int(
            entry.get("max_candidates"),
            f"$.candidate_linking.us017_cross_encoder.selected.{terminology}.max_candidates",
        )
        if threshold != type_config.cross_encoder_threshold:
            raise ProductionConfigError(
                f"$.candidate_linking.{terminology}: cross-encoder threshold conflicts "
                "with historical US-017 calibration"
            )
        if max_candidates != type_config.max_candidates:
            raise ProductionConfigError(
                f"$.candidate_linking.{terminology}: cross-encoder maximum conflicts "
                "with historical US-017 calibration"
            )


def _validate_legacy_type_thresholds(value: Any) -> None:
    obj = _object(value, "$.type_thresholds")
    _expect_exact_keys(
        obj,
        {"strategy", "learned_thresholds", "macro_f1_safety_floor"},
        "$.type_thresholds",
    )
    _string(obj["strategy"], "$.type_thresholds.strategy")
    _string(obj["learned_thresholds"], "$.type_thresholds.learned_thresholds")
    _unit_float(
        obj["macro_f1_safety_floor"], "$.type_thresholds.macro_f1_safety_floor"
    )


def _resolved_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    return candidate.resolve()


def _read_json_object(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProductionConfigError(
            f"cannot read valid JSON production config {path}: {exc}"
        ) from exc
    return _object(value, "$")


def _object(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ProductionConfigError(f"{location}: expected an object")
    if not all(isinstance(key, str) for key in value):
        raise ProductionConfigError(f"{location}: object keys must be strings")
    return value


def _expect_exact_keys(
    value: Mapping[str, Any], expected: set[str], location: str
) -> None:
    observed = set(value)
    missing = sorted(expected - observed)
    unknown = sorted(observed - expected)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing={missing}")
        if unknown:
            details.append(f"unknown={unknown}")
        raise ProductionConfigError(f"{location}: invalid fields ({'; '.join(details)})")


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProductionConfigError(f"{location}: expected a non-empty string")
    return value


def _boolean(value: Any, location: str) -> bool:
    if type(value) is not bool:
        raise ProductionConfigError(f"{location}: expected a boolean")
    return value


def _nonnegative_int(value: Any, location: str) -> int:
    if type(value) is not int or value < 0:
        raise ProductionConfigError(f"{location}: expected a non-negative integer")
    return value


def _positive_int(value: Any, location: str) -> int:
    result = _nonnegative_int(value, location)
    if result == 0:
        raise ProductionConfigError(f"{location}: expected a positive integer")
    return result


def _unit_float(value: Any, location: str) -> float:
    if type(value) not in {int, float}:
        raise ProductionConfigError(f"{location}: expected a finite number in [0, 1]")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ProductionConfigError(f"{location}: expected a finite number in [0, 1]")
    return result


def _enum(value: Any, allowed: Sequence[str], location: str) -> str:
    result = _string(value, location)
    if result not in allowed:
        raise ProductionConfigError(
            f"{location}: expected one of {', '.join(repr(item) for item in allowed)}"
        )
    return result


def _string_sequence(value: Any, location: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ProductionConfigError(f"{location}: expected an array")
    result = tuple(_string(item, f"{location}[{index}]") for index, item in enumerate(value))
    if len(set(result)) != len(result):
        raise ProductionConfigError(f"{location}: values must be unique")
    return result


def _required_enum_sequence(
    value: Any, required: Sequence[str], location: str
) -> tuple[str, ...]:
    result = _string_sequence(value, location)
    if result != tuple(required):
        raise ProductionConfigError(
            f"{location}: expected exactly {', '.join(required)} in canonical order"
        )
    return result


def _safe_local_path(value: Any, location: str) -> Path:
    raw = _string(value, location)
    if "\\" in raw or raw.startswith(("~", "file:", "http:", "https:")):
        raise ProductionConfigError(f"{location}: expected a safe repo-relative local path")
    if any(part in {"", ".", ".."} for part in raw.split("/")):
        raise ProductionConfigError(f"{location}: expected a safe repo-relative local path")
    candidate = PurePosixPath(raw)
    if candidate.is_absolute() or ":" in candidate.parts[0]:
        raise ProductionConfigError(f"{location}: expected a safe repo-relative local path")
    return Path(candidate.as_posix())


__all__ = [
    "AssertionProductionConfig",
    "CandidateProductionConfig",
    "CandidateTypeProductionConfig",
    "DEFAULT_PRODUCTION_CONFIG_PATH",
    "ExtractionProductionConfig",
    "LocalModelConfig",
    "MAX_LOCAL_MODEL_PARAMETERS",
    "PRODUCTION_CONFIG_SCHEMA_VERSION",
    "ProductionConfigError",
    "ProductionPipelineConfig",
    "RuntimePolicy",
    "load_production_config",
    "production_config_sha256",
]
