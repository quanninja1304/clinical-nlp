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


def test_readmes_document_setup_inference_local_weights_and_gpu():
    text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    for phrase in (
        "## Setup",
        "## Training Or Weight Loading",
        "python scripts/run_batch_inference.py",
        "python scripts/verify/run_official_score_simulator.py --fixture tests/fixtures/scoring",
        "python scripts/verify/check_submission_package.py output.zip --input-dir test/input",
        "python scripts/verify/check_reproducibility_package.py",
    ):
        assert phrase in text

    model_readme = (PROJECT_ROOT / "models/us013-neural-ner/README.md").read_text(
        encoding="utf-8"
    )
    normalized_model_readme = " ".join(model_readme.split())
    for phrase in (
        "trained weights",
        "RTX 3090-class GPU",
        "Normal inference is local-only",
        "rule-based extractor",
    ):
        assert phrase in normalized_model_readme


def test_requirements_are_pinned():
    lines = [
        line.strip()
        for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]

    assert lines
    assert all("==" in line for line in lines)
    assert "pytest==7.4.4" in lines
    assert "torch==2.9.1" in lines
    assert "transformers==4.57.6" in lines
    assert "accelerate==1.12.0" in lines
    assert "numpy==2.5.1" in lines


def test_manifest_records_required_data_model_and_commands():
    manifest = json.loads(
        (PROJECT_ROOT / "configs/reproducibility_manifest.json").read_text(encoding="utf-8")
    )

    entries = {entry["role"]: entry for entry in manifest["model"]["entries"]}
    assert set(entries) >= {
        "fallback_ablation_baseline",
        "neural_ner",
        "embedding_retrieval",
        "candidate_pool_cross_encoder_reranker",
    }
    assert entries["fallback_ablation_baseline"]["parameter_count"] == 0
    assert entries["fallback_ablation_baseline"]["weights_required"] is False
    assert entries["neural_ner"]["parameter_count"] <= 9_000_000_000
    assert entries["neural_ner"]["uses_external_api"] is False
    assert entries["neural_ner"]["weights_required"] is True
    assert entries["neural_ner"]["weights_committed"] is False
    assert entries["embedding_retrieval"]["parameter_count"] == 117_653_760
    assert entries["embedding_retrieval"]["uses_external_api"] is False
    assert entries["embedding_retrieval"]["weights_committed"] is False
    assert entries["embedding_retrieval"]["indexes_committed"] is False
    assert entries["candidate_pool_cross_encoder_reranker"]["parameter_count"] == 117_654_145
    assert entries["candidate_pool_cross_encoder_reranker"]["uses_external_api"] is False
    assert entries["candidate_pool_cross_encoder_reranker"]["weights_committed"] is False
    assert manifest["model"]["active_extraction_mode"] == "rule"
    assert manifest["model"]["active_extraction_implementation"] == (
        "clinical_nlp.extraction.rule_based"
    )
    assert set(manifest["model"]["supported_extraction_modes"]) == {
        "rule",
        "neural",
        "rule_neural_hybrid",
    }
    decision = manifest["model"]["benchmark_decision"]
    assert decision["selected_mode"] == "rule"
    assert decision["neural_underperforms_rule"] is True
    assert decision["scores"] == {
        "rule": 1.0,
        "neural": 0.13333333333333333,
        "rule_neural_hybrid": 0.8181818181818182,
    }
    assert manifest["model"]["normal_inference_network_required"] is False
    candidate_linking = manifest["model"]["candidate_linking"]
    assert candidate_linking["active_mode"] == "alias"
    assert set(candidate_linking["supported_modes"]) == {
        "alias",
        "embedding",
        "combined",
        "cross_encoder",
    }
    assert candidate_linking["benchmark_decision"]["selected_by_terminology"] == {
        "icd10": "alias",
        "rxnorm": "alias",
    }
    assert candidate_linking["us017_reranking_benchmark"]["selected_by_terminology"] == {
        "icd10": "alias",
        "rxnorm": "alias",
    }
    for entry in entries.values():
        assert (PROJECT_ROOT / entry["local_path"]).exists()
    assert (PROJECT_ROOT / manifest["data"]["training_root"]).exists()
    assert (PROJECT_ROOT / manifest["data"]["terminology_root"]).exists()
    assert manifest["data"]["stress_evaluation_root"] == (
        "data/stress/private_like"
    )
    assert manifest["data"]["stress_evaluation_fingerprint_sha256"] == (
        "1cadd17de8b760626e1073fe8f0a0974aea782c10f35ae6f729ba74394eade31"
    )
    stress = manifest["stress_evaluation"]
    assert stress["frozen_before_evaluation"] is True
    assert stress["used_for_training"] is False
    assert stress["used_for_tuning_or_model_selection"] is False
    assert stress["public_test_labels_or_predictions_used"] is False
    assert stress["execution"]["raw_report_status"] == "failed"
    assert stress["execution"]["component_statuses"] == {
        "extraction": "completed",
        "assertions": "failed",
        "candidates": "partial",
        "end_to_end": "failed",
    }
    assert stress["execution"]["oom_occurrences"] == 0
    assert stress["extraction_text_score"]["rule"] > stress[
        "extraction_text_score"
    ]["rule_neural_hybrid"]
    assert manifest["hardware_assumptions"]["gpu_required_for_neural"] is True
    assert "RTX 3090 Ti" in manifest["hardware_assumptions"]["verified_gpu"]
    assert manifest["commands"]["train_ner"] == "python scripts/train_ner.py"
    assert "eval_rule_ner" in manifest["commands"]
    assert "eval_neural_ner" in manifest["commands"]
    assert "eval_hybrid_ner" in manifest["commands"]
    assert "benchmark_ner_ablation" in manifest["commands"]
    assert "build_embedding_indexes" in manifest["commands"]
    assert "eval_candidate_alias" in manifest["commands"]
    assert "eval_candidate_embedding" in manifest["commands"]
    assert "eval_candidate_combined" in manifest["commands"]
    assert "train_cross_encoder" in manifest["commands"]
    assert "eval_candidate_cross_encoder" in manifest["commands"]
    assert "eval_llm_vs_cross_encoder" in manifest["commands"]
    assert "benchmark_cross_encoder" in manifest["commands"]
    assert "check_us017" in manifest["commands"]
    assert "calibrate_embedding_thresholds" in manifest["commands"]
    assert "runtime_guard" in manifest["commands"]
    assert manifest["commands"]["eval_stress_pipeline"].endswith("--all")
    assert "batch_inference" in manifest["commands"]
    assert (
        "--production-config configs/tuning/selected_thresholds.json"
        in manifest["commands"]["batch_inference"]
    )
    assert manifest["thresholds"]["selected_configuration"] == "A"
    assert manifest["thresholds"]["stress_evaluation_usage"] == (
        "diagnostic_only_not_tuning_or_selection"
    )


def test_one_canonical_production_config_is_shared_by_registries_and_commands():
    manifest = json.loads(
        (PROJECT_ROOT / "configs/reproducibility_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    runtime = json.loads(
        (PROJECT_ROOT / "configs/runtime_constraints.json").read_text(
            encoding="utf-8"
        )
    )
    selected_path = manifest["thresholds"]["selected"]
    selected = json.loads((PROJECT_ROOT / selected_path).read_text(encoding="utf-8"))

    assert runtime["production_config"]["path"] == selected_path
    assert runtime["production_config"]["schema_version"] == selected["schema_version"]
    assert runtime["production_config"]["config_version"] == selected["config_version"]
    assert runtime["production_config"]["selected_configuration"] == "A"
    assert selected["extraction"]["method"] == "rule"
    assert selected["assertion"]["method"] == "rule"
    assert selected["candidate_linking"]["method"] == "alias"
    assert any(
        len(command) >= 4
        and command[-3].endswith("error_analysis_report.py")
        and command[-2:] == ("--pipeline", "final")
        for command in REHEARSAL_COMMANDS
    )
    assert any(
        command[-1] == "scripts/verify/compare_pareto_configurations.py"
        for command in REHEARSAL_COMMANDS
    )


def test_model_weights_caches_and_generated_outputs_are_ignored():
    root_ignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (
        ".conda/",
        "__pycache__/",
        "harness.db",
        "scripts/bin/harness-cli",
        ".cache/",
        "checkpoints/",
        "*.pt",
        "*.safetensors",
        "output/",
        "output.zip",
    ):
        assert pattern in root_ignore

    model_ignore = (PROJECT_ROOT / "models/us013-neural-ner/.gitignore").read_text(
        encoding="utf-8"
    )
    assert model_ignore.splitlines() == [
        "*",
        "!.gitignore",
        "!README.md",
        "!manifest.json",
    ]

    embedding_ignore = (
        PROJECT_ROOT / "models/us015-multilingual-embedding/.gitignore"
    ).read_text(encoding="utf-8")
    assert embedding_ignore.splitlines() == [
        "*",
        "!.gitignore",
        "!README.md",
        "!manifest.json",
    ]

    cross_encoder_ignore = (
        PROJECT_ROOT / "models/us017-cross-encoder/.gitignore"
    ).read_text(encoding="utf-8")
    assert cross_encoder_ignore.splitlines() == [
        "*",
        "!.gitignore",
        "!README.md",
        "!manifest.json",
    ]


def test_neural_model_metadata_matches_runtime_and_reproducibility_registries():
    runtime = json.loads(
        (PROJECT_ROOT / "configs/runtime_constraints.json").read_text(encoding="utf-8")
    )
    reproducibility = json.loads(
        (PROJECT_ROOT / "configs/reproducibility_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    artifact = json.loads(
        (PROJECT_ROOT / "models/us013-neural-ner/manifest.json").read_text(
            encoding="utf-8"
        )
    )

    runtime_neural = next(
        model
        for model in runtime["models"]
        if model["name"] == "us013-multilingual-distilbert-ner"
    )
    reproducibility_neural = next(
        model
        for model in reproducibility["model"]["entries"]
        if model["role"] == "neural_ner"
    )
    for field in (
        "name",
        "model_name",
        "source",
        "local_path",
        "parameter_count",
        "uses_external_api",
    ):
        assert runtime_neural[field] == artifact[field]
        assert reproducibility_neural[field] == artifact[field]

    assert artifact["active_extraction_mode"] == "rule"
    assert artifact["active_extraction_implementation"] == (
        "clinical_nlp.extraction.rule_based"
    )
    assert artifact["supported_extraction_modes"] == reproducibility["model"][
        "supported_extraction_modes"
    ]
    assert artifact["mode_implementations"] == reproducibility["model"][
        "mode_implementations"
    ]
    assert artifact["benchmark_decision"] == reproducibility["model"][
        "benchmark_decision"
    ]


def test_embedding_model_metadata_matches_runtime_and_reproducibility_registries():
    runtime = json.loads(
        (PROJECT_ROOT / "configs/runtime_constraints.json").read_text(encoding="utf-8")
    )
    reproducibility = json.loads(
        (PROJECT_ROOT / "configs/reproducibility_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    artifact = json.loads(
        (PROJECT_ROOT / "models/us015-multilingual-embedding/manifest.json").read_text(
            encoding="utf-8"
        )
    )

    runtime_embedding = next(
        model
        for model in runtime["models"]
        if model["name"] == "us015-paraphrase-multilingual-minilm-l12-v2"
    )
    reproducibility_embedding = next(
        model
        for model in reproducibility["model"]["entries"]
        if model["role"] == "embedding_retrieval"
    )
    for field in (
        "name",
        "model_name",
        "source",
        "source_url",
        "local_path",
        "parameter_count",
        "parameter_count_status",
        "license",
        "revision",
        "embedding_dimension",
        "weights_sha256",
        "encoder_compatibility_fingerprint",
        "uses_external_api",
    ):
        assert runtime_embedding[field] == artifact[field]
        assert reproducibility_embedding[field] == artifact[field]

    assert artifact["weights_committed"] is False
    assert artifact["indexes_committed"] is False
    runtime_linking = next(
        stage
        for stage in runtime["pipeline_stages"]
        if stage["name"] == "candidate_linking"
    )
    assert runtime_linking["index_schema_version"] == artifact["index_schema_version"]
    assert reproducibility["model"]["candidate_linking"][
        "index_schema_version"
    ] == artifact["index_schema_version"]


def test_rehearsal_commands_cover_guard_validator_scorer_and_batch():
    commands = [" ".join(command) for command in REHEARSAL_COMMANDS]

    assert any("check_runtime_constraints.py" in command for command in commands)
    assert any("check_submission_package.py --dry-run" in command for command in commands)
    assert any("run_official_score_simulator.py" in command for command in commands)
    assert any("error_analysis_report.py" in command for command in commands)

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "scripts/run_batch_inference.py" in readme
    assert "scripts/verify/error_analysis_report.py" in readme
