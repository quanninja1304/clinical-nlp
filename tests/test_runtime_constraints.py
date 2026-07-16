import json

from clinical_nlp.runtime import API_CREDENTIAL_NAMES, evaluate_runtime_constraints


def _write_config(tmp_path, config):
    config_path = tmp_path / "runtime_constraints.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path


def _base_config(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    source_dir = tmp_path / "src"
    source_dir.mkdir()
    (source_dir / "pipeline.py").write_text("def predict(text):\n    return []\n", encoding="utf-8")
    return {
        "models": [
            {
                "name": "local-rules",
                "model_name": "local-rules",
                "source": "project-local fixture",
                "local_path": "model",
                "parameter_count": 0,
                "uses_external_api": False,
            }
        ],
        "pipeline_stages": [
            {
                "name": "batch_inference",
                "implementation": "fixture.pipeline",
                "external_api": False,
                "network_required": False,
                "normal_inference_credentials": [],
            }
        ],
        "scan_paths": ["src"],
        "weight_download_credentials": [],
    }


def _evaluate(tmp_path, config, env=None):
    config_path = _write_config(tmp_path, config)
    return evaluate_runtime_constraints(
        config_path.name,
        project_root=tmp_path,
        env={} if env is None else env,
    )


def test_default_runtime_registry_passes():
    report = evaluate_runtime_constraints(env={})

    assert report.passed is True
    assert report.models_checked == 6
    assert report.stages_checked == 4
    assert report.scanned_files >= 1


def test_default_registry_is_aligned_with_selected_production_config():
    with open("configs/runtime_constraints.json", encoding="utf-8") as handle:
        registry = json.load(handle)
    with open(registry["production_config"]["path"], encoding="utf-8") as handle:
        selected = json.load(handle)

    metadata = registry["production_config"]
    assert metadata["schema_version"] == selected["schema_version"]
    assert metadata["config_version"] == selected["config_version"]
    assert metadata["selected_configuration"] == selected["selected_configuration"]
    stages = {stage["name"]: stage for stage in registry["pipeline_stages"]}
    assert stages["entity_extraction"]["active_mode"] == selected["extraction"]["method"]
    assert stages["assertion_prediction"]["active_mode"] == selected["assertion"]["method"]
    assert stages["candidate_linking"]["active_mode"] == selected["candidate_linking"]["method"]
    assert stages["candidate_linking"]["active_reranker"] == selected[
        "candidate_linking"
    ]["active_reranker"]


def test_runtime_guard_rejects_production_mode_drift(tmp_path):
    config = _base_config(tmp_path)
    production_path = tmp_path / "selected.json"
    production_path.write_text(
        json.dumps(
            {
                "schema_version": "clinical-nlp-production-config-v1",
                "config_version": "1.0.0",
                "selected_configuration": "A",
                "status": "selected",
                "runtime_policy": {
                    "uses_external_api": False,
                    "network_required": False,
                },
                "extraction": {"method": "rule"},
                "assertion": {"method": "rule"},
                "candidate_linking": {
                    "method": "alias",
                    "active_reranker": "none",
                },
            }
        ),
        encoding="utf-8",
    )
    config["production_config"] = {
        "path": production_path.name,
        "schema_version": "clinical-nlp-production-config-v1",
        "config_version": "1.0.0",
        "selected_configuration": "A",
    }
    common = {
        "external_api": False,
        "network_required": False,
        "normal_inference_credentials": [],
    }
    config["pipeline_stages"] = [
        {
            "name": "entity_extraction",
            "active_mode": "neural",
            "implementation": "fixture.extraction",
            **common,
        },
        {
            "name": "assertion_prediction",
            "active_mode": "rule",
            "implementation": "fixture.assertions",
            **common,
        },
        {
            "name": "candidate_linking",
            "active_mode": "alias",
            "active_reranker": "none",
            "implementation": "fixture.linking",
            **common,
        },
    ]

    report = _evaluate(tmp_path, config)

    assert report.passed is False
    assert "production_mode_drift" in _issue_codes(report)


def test_default_registry_preserves_rule_baseline_and_registers_local_neural_model():
    with open("configs/runtime_constraints.json", encoding="utf-8") as handle:
        config = json.load(handle)

    models = {model["name"]: model for model in config["models"]}
    assert "rule-based-clinical-nlp-baseline" in models
    neural = models["us013-multilingual-distilbert-ner"]
    assert neural["model_name"] == "distilbert-base-multilingual-cased"
    assert neural["parameter_count"] <= 9_000_000_000
    assert neural["uses_external_api"] is False
    extraction_stage = config["pipeline_stages"][0]
    assert extraction_stage["active_mode"] == "rule"
    assert extraction_stage["implementation"] == "clinical_nlp.extraction.rule_based"
    assert set(extraction_stage["supported_modes"]) == {
        "rule",
        "neural",
        "rule_neural_hybrid",
    }
    assert extraction_stage["mode_implementations"] == {
        "rule": "clinical_nlp.extraction.rule_based",
        "neural": "clinical_nlp.extraction.neural",
        "rule_neural_hybrid": "clinical_nlp.extraction.hybrid",
    }


def test_default_registry_registers_us017_as_local_lab_only_reranker():
    with open("configs/runtime_constraints.json", encoding="utf-8") as handle:
        config = json.load(handle)

    models = {model["name"]: model for model in config["models"]}
    reranker = models["us017-multilingual-minilm-cross-encoder"]
    assert reranker["parameter_count"] == 117654145
    assert reranker["parameter_count"] < 1_000_000_000
    assert reranker["uses_external_api"] is False
    assert reranker["local_path"] == "models/us017-cross-encoder"

    candidate_stage = next(
        stage for stage in config["pipeline_stages"]
        if stage["name"] == "candidate_linking"
    )
    assert candidate_stage["active_mode"] == "alias"
    assert candidate_stage["active_reranker"] == "none"
    assert "cross_encoder" in candidate_stage["supported_modes"]
    assert candidate_stage["cross_encoder_pool_method"] == "combined"


def test_default_registry_registers_us014_local_models_and_keeps_rule_active():
    with open("configs/runtime_constraints.json", encoding="utf-8") as handle:
        config = json.load(handle)

    models = {model["name"]: model for model in config["models"]}
    small = models["us014-qwen3-4b-instruct-2507"]
    ceiling = models["us014-qwen3-8b-quality-ceiling"]
    assert small["model_name"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert small["parameter_count"] == 4022468096
    assert small["non_thinking_mode"] == "native_non_thinking_only"
    assert ceiling["model_name"] == "Qwen/Qwen3-8B"
    assert ceiling["parameter_count"] == 8190735360
    assert ceiling["non_thinking_mode"] == (
        "chat_template_enable_thinking_false_required"
    )
    for model in (small, ceiling):
        assert model["parameter_count"] <= 9_000_000_000
        assert model["license"] == "Apache-2.0"
        assert model["uses_external_api"] is False
        assert model["local_path"] == "models/us014-self-hosted-llm"

    assertion_stage = next(
        stage
        for stage in config["pipeline_stages"]
        if stage["name"] == "assertion_prediction"
    )
    assert assertion_stage["active_mode"] == "rule"
    assert assertion_stage["implementation"] == "clinical_nlp.assertions.rule_based"
    assert set(assertion_stage["supported_modes"]) == {
        "rule",
        "llm",
        "gated_llm",
    }
    assert assertion_stage["invalid_response_action"] == (
        "atomic_rule_baseline_fallback"
    )

    candidate_stage = next(
        stage
        for stage in config["pipeline_stages"]
        if stage["name"] == "candidate_linking"
    )
    assert candidate_stage["active_mode"] == "alias"
    assert candidate_stage["active_reranker"] == "none"
    assert candidate_stage["llm_reranker_role"] == "fixed_pool_benchmark_only"


def test_credential_scan_includes_required_api_names():
    assert set(API_CREDENTIAL_NAMES) >= {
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
    }


def test_fails_when_model_exceeds_9b_parameters(tmp_path):
    config = _base_config(tmp_path)
    config["models"][0]["parameter_count"] = 9_000_000_001

    report = _evaluate(tmp_path, config)

    assert report.passed is False
    assert _issue_codes(report) == {"model_too_large"}


def test_fails_when_registered_model_missing_required_fields(tmp_path):
    config = _base_config(tmp_path)
    config["models"][0].pop("local_path")

    report = _evaluate(tmp_path, config)

    assert report.passed is False
    assert "missing_model_field" in _issue_codes(report)


def test_fails_when_model_name_or_api_declaration_is_missing_or_untyped(tmp_path):
    config = _base_config(tmp_path)
    config["models"][0].pop("model_name")
    config["models"][0]["uses_external_api"] = "false"

    report = _evaluate(tmp_path, config)

    assert report.passed is False
    assert {"missing_model_field", "invalid_model_field"} <= _issue_codes(report)


def test_fails_when_registered_model_declares_external_api(tmp_path):
    config = _base_config(tmp_path)
    config["models"][0]["uses_external_api"] = True

    report = _evaluate(tmp_path, config)

    assert report.passed is False
    assert _issue_codes(report) == {"model_external_api_declared"}


def test_fails_when_stage_declares_external_api_or_network(tmp_path):
    config = _base_config(tmp_path)
    config["pipeline_stages"][0]["external_api"] = True
    config["pipeline_stages"][0]["network_required"] = True

    report = _evaluate(tmp_path, config)

    assert report.passed is False
    assert {"external_api_declared", "network_required"} <= _issue_codes(report)


def test_fails_when_stage_compliance_fields_are_missing_or_untyped(tmp_path):
    config = _base_config(tmp_path)
    config["pipeline_stages"][0].pop("implementation")
    config["pipeline_stages"][0]["external_api"] = "false"
    config["pipeline_stages"][0]["normal_inference_credentials"] = "OPENAI_API_KEY"

    report = _evaluate(tmp_path, config)

    assert report.passed is False
    assert {"missing_stage_field", "invalid_stage_field"} <= _issue_codes(report)


def test_fails_when_inference_requires_external_api_credentials(tmp_path):
    config = _base_config(tmp_path)
    config["pipeline_stages"][0]["normal_inference_credentials"] = ["OPENAI_API_KEY"]

    report = _evaluate(tmp_path, config)

    assert report.passed is False
    assert "credential_required" in _issue_codes(report)


def test_environment_api_key_presence_is_reported_without_failing(tmp_path):
    config = _base_config(tmp_path)

    report = _evaluate(
        tmp_path,
        config,
        env={"OPENAI_API_KEY": "present", "HF_TOKEN": "present"},
    )

    assert report.passed is True
    assert report.environment_credentials_present == ("OPENAI_API_KEY",)
    assert report.hf_token_present is True
    assert {warning.code for warning in report.warnings} == {
        "credential_env_present",
        "hf_token_env_present",
    }


def test_fails_when_source_reads_external_api_credential(tmp_path):
    config = _base_config(tmp_path)
    source_path = tmp_path / "src" / "pipeline.py"
    source_path.write_text(
        "import os\nSECRET = os.environ.get('GROQ_API_KEY')\n",
        encoding="utf-8",
    )

    report = _evaluate(tmp_path, config)

    assert report.passed is False
    assert "credential_reference" in _issue_codes(report)


def test_hf_token_is_allowed_for_download_but_not_normal_inference(tmp_path):
    config = _base_config(tmp_path)
    config["weight_download_credentials"] = ["HF_TOKEN"]

    download_report = _evaluate(tmp_path, config)

    assert download_report.passed is True

    config["pipeline_stages"][0]["normal_inference_credentials"] = ["HF_TOKEN"]
    normal_report = _evaluate(tmp_path, config)

    assert normal_report.passed is False
    assert "credential_required" in _issue_codes(normal_report)


def test_fails_when_source_uses_network_library(tmp_path):
    config = _base_config(tmp_path)
    source_path = tmp_path / "src" / "pipeline.py"
    source_path.write_text("import requests\nrequests.get('https://example.com')\n", encoding="utf-8")

    report = _evaluate(tmp_path, config)

    assert report.passed is False
    assert "network_reference" in _issue_codes(report)


def _issue_codes(report):
    return {issue.code for issue in report.issues}
