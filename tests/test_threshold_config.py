from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from clinical_nlp.runtime import (
    DEFAULT_PRODUCTION_CONFIG_PATH,
    ProductionConfigError,
    load_production_config,
    production_config_sha256,
)
from clinical_nlp.validation.official_schema import OFFICIAL_ENTITY_TYPES


def _payload() -> dict[str, object]:
    return json.loads(DEFAULT_PRODUCTION_CONFIG_PATH.read_text(encoding="utf-8"))


def _write_config(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "production.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def test_canonical_production_config_selects_lightest_pipeline() -> None:
    config = load_production_config()

    assert DEFAULT_PRODUCTION_CONFIG_PATH.is_absolute()
    assert DEFAULT_PRODUCTION_CONFIG_PATH.is_file()
    assert config.source_path == DEFAULT_PRODUCTION_CONFIG_PATH
    assert config.source_path_repo_relative == Path(
        "configs/tuning/selected_thresholds.json"
    )
    assert config.schema_version == "clinical-nlp-production-config-v1"
    assert config.config_version == "1.0.0"
    assert config.config_id == "us016-production-a-rule-rule-alias-v1"
    assert config.selected_configuration == "A"
    assert config.status == "selected"
    assert config.tuned_on == Path("data/training/splits/dev.jsonl")
    assert config.official_test_usage == "forbidden"
    assert (
        config.stress_evaluation_usage
        == "diagnostic_only_not_tuning_or_selection"
    )

    assert config.extraction.method == "rule"
    assert config.assertion.method == "rule"
    assert config.candidate.method == "alias"
    assert config.candidate_linking is config.candidate
    assert config.candidate.active_reranker == "none"
    assert set(config.extraction.neural_confidence_thresholds) == set(
        OFFICIAL_ENTITY_TYPES
    )
    assert len(config.extraction.neural_confidence_thresholds) == 5
    assert set(config.extraction.neural_confidence_thresholds.values()) == {0.0}
    assert config.extraction.neural_confidence_threshold == 0.0

    assert config.runtime_policy.uses_external_api is False
    assert config.runtime_policy.network_required is False
    assert config.runtime_policy.normal_inference_credentials == ()
    for model in (
        config.extraction.neural_model,
        config.assertion.llm_model,
        config.candidate.embedding_model,
        config.candidate.cross_encoder_model,
    ):
        assert model.active is False
        assert model.uses_external_api is False
        assert model.network_required is False
        assert not model.local_path.is_absolute()
        assert model.parameter_count <= 9_000_000_000


def test_runtime_factory_methods_preserve_calibrated_values() -> None:
    config = load_production_config()

    linker_configs = config.linker_configs()
    diagnosis = linker_configs[OFFICIAL_ENTITY_TYPES[3]]
    medication = linker_configs[OFFICIAL_ENTITY_TYPES[4]]
    assert (diagnosis.terminology, diagnosis.threshold, diagnosis.max_candidates) == (
        "icd10",
        0.5,
        5,
    )
    assert (
        diagnosis.retrieval_threshold,
        diagnosis.embedding_threshold,
        diagnosis.embedding_retrieval_threshold,
    ) == (0.25, 0.7, 0.25)
    assert (
        medication.terminology,
        medication.threshold,
        medication.max_candidates,
    ) == ("rxnorm", 0.8, 3)
    assert (
        medication.retrieval_threshold,
        medication.embedding_threshold,
        medication.embedding_retrieval_threshold,
    ) == (0.25, 0.8, 0.25)

    cross_configs = config.cross_encoder_configs()
    assert cross_configs["icd10"].score_threshold == 0.55
    assert cross_configs["icd10"].max_candidates == 5
    assert cross_configs["rxnorm"].score_threshold == 0.5
    assert cross_configs["rxnorm"].max_candidates == 3


def test_config_digest_hashes_exact_tracked_bytes() -> None:
    expected = hashlib.sha256(DEFAULT_PRODUCTION_CONFIG_PATH.read_bytes()).hexdigest()
    assert production_config_sha256() == expected
    assert len(expected) == 64


@pytest.mark.parametrize(
    ("mutation", "expected_error"),
    [
        (
            lambda payload: payload.update({"unexpected": True}),
            "unknown=['unexpected']",
        ),
        (
            lambda payload: payload.update({"official_test_usage": "allowed"}),
            "official_test_usage",
        ),
        (
            lambda payload: payload["runtime_policy"].update(  # type: ignore[union-attr]
                {"network_required": True}
            ),
            "local, offline, and credential-free",
        ),
        (
            lambda payload: payload["extraction"][  # type: ignore[index]
                "neural_confidence_thresholds"
            ].pop(OFFICIAL_ENTITY_TYPES[0]),
            "exactly the five official entity types",
        ),
        (
            lambda payload: payload["candidate_linking"]["diagnosis"].update(  # type: ignore[index]
                {"terminology": "rxnorm"}
            ),
            "CHẨN_ĐOÁN/icd10 mapping",
        ),
        (
            lambda payload: payload["candidate_linking"]["medication"].update(  # type: ignore[index]
                {"threshold": float("inf")}
            ),
            "finite number in [0, 1]",
        ),
        (
            lambda payload: payload["candidate_linking"]["diagnosis"].update(  # type: ignore[index]
                {"max_candidates": 0}
            ),
            "positive integer",
        ),
        (
            lambda payload: payload["assertion"]["llm_model"].update(  # type: ignore[index]
                {"uses_external_api": True}
            ),
            "self-hosted and offline",
        ),
        (
            lambda payload: payload["candidate_linking"]["embedding_model"].update(  # type: ignore[index]
                {"local_path": "../weights"}
            ),
            "safe repo-relative local path",
        ),
        (
            lambda payload: payload["candidate_linking"]["cross_encoder_model"].update(  # type: ignore[index]
                {"parameter_count": 9_000_000_001}
            ),
            "9B runtime ceiling",
        ),
    ],
)
def test_loader_rejects_unsafe_or_malformed_config(
    tmp_path: Path,
    mutation: object,
    expected_error: str,
) -> None:
    payload = copy.deepcopy(_payload())
    mutation(payload)  # type: ignore[operator]

    with pytest.raises(ProductionConfigError, match=expected_error.replace("[", r"\[").replace("]", r"\]")):
        load_production_config(_write_config(tmp_path, payload))


def test_historical_threshold_evidence_remains_in_single_config() -> None:
    payload = _payload()
    candidate = payload["candidate_linking"]

    assert "us015_method_ablation" in candidate  # type: ignore[operator]
    assert "us017_cross_encoder" in candidate  # type: ignore[operator]
    assert payload["type_thresholds"] == {
        "strategy": "deterministic_rule_based",
        "learned_thresholds": "not_applicable",
        "macro_f1_safety_floor": 0.4,
    }
