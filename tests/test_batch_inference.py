import json
import zipfile

import pytest

from clinical_nlp.batch import (
    BatchInferencePipeline,
    build_default_pipeline,
    build_pipeline_from_production_config,
    run_batch_inference,
)
from clinical_nlp.extraction import (
    HybridEntityExtractor,
    NeuralEntityExtractor,
    RuleBasedEntityExtractor,
)
from clinical_nlp.linking import (
    ALIAS_METHOD,
    COMBINED_METHOD,
    CROSS_ENCODER_METHOD,
    CrossEncoderCandidateLinker,
)
from clinical_nlp.terminology import ICD10, RXNORM
from clinical_nlp.validation.official_schema import validate_file_payload, validate_submission_package
from scripts import run_batch_inference as batch_cli


class FailingPipeline:
    def predict(self, text):
        if "boom" in text:
            raise RuntimeError("forced failure")
        return []


def _read_output_json(output_dir, name):
    return json.loads((output_dir / f"{name}.json").read_text(encoding="utf-8"))


def test_batch_runner_writes_matching_json_files_and_valid_zip(tmp_path):
    input_dir = tmp_path / "test" / "input"
    output_dir = tmp_path / "output"
    zip_path = tmp_path / "output.zip"
    log_path = tmp_path / "batch_inference_errors.jsonl"
    input_dir.mkdir(parents=True)
    (input_dir / "1.txt").write_text("Chan doan viem phoi, dung aspirin.", encoding="utf-8")
    (input_dir / "2.txt").write_text("", encoding="utf-8")
    (input_dir / "3.txt").write_text("Khong ghi nhan thuc the y khoa.", encoding="utf-8")
    (input_dir / "4.txt").write_text(("Benh nhan dau dau. " * 200).strip(), encoding="utf-8")

    report = run_batch_inference(
        input_dir,
        output_dir=output_dir,
        zip_path=zip_path,
        log_path=log_path,
    )

    assert report.total_files == 4
    assert report.failed == 0
    assert report.crash_rate == 0.0
    assert report.package_validated is True
    production = report.to_dict()["production_configuration"]
    assert production["selected_configuration"] == "A"
    assert production["source_path"].endswith(
        "configs/tuning/selected_thresholds.json"
    )
    assert production["overrides"] == []
    assert len(production["sha256"]) == 64
    candidate_linking = report.to_dict()["candidate_linking"]
    assert candidate_linking["requested_method"] == ALIAS_METHOD
    assert candidate_linking["effective_method"] == ALIAS_METHOD
    assert {
        terminology: details["status"]
        for terminology, details in candidate_linking["per_terminology"].items()
    } == {ICD10: "alias", RXNORM: "alias"}
    assert sorted(path.name for path in output_dir.glob("*.json")) == [
        "1.json",
        "2.json",
        "3.json",
        "4.json",
    ]
    validate_submission_package(zip_path, input_dir=input_dir)
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.namelist() == [
            "output/1.json",
            "output/2.json",
            "output/3.json",
            "output/4.json",
        ]


def test_batch_outputs_are_valid_entity_payloads(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    raw_text = "Me benh nhan co dai thao duong type 2. Tien su dung aspirin."
    (input_dir / "1.txt").write_text(raw_text, encoding="utf-8")

    run_batch_inference(input_dir, output_dir=output_dir, zip_path=tmp_path / "output.zip")

    payload = _read_output_json(output_dir, "1")
    validate_file_payload(payload, raw_text=raw_text)
    by_text = {entity["text"]: entity for entity in payload}
    assert by_text["dai thao duong type 2"]["assertions"] == ["isFamily"]
    assert by_text["dai thao duong type 2"]["candidates"] == ["E11"]
    assert by_text["aspirin"]["assertions"] == ["isHistorical"]
    assert by_text["aspirin"]["candidates"] == ["1191"]


def test_single_pipeline_failure_writes_empty_json_and_logs_error(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    log_path = tmp_path / "errors.jsonl"
    input_dir.mkdir()
    (input_dir / "1.txt").write_text("ok", encoding="utf-8")
    (input_dir / "2.txt").write_text("boom", encoding="utf-8")

    report = run_batch_inference(
        input_dir,
        output_dir=output_dir,
        zip_path=tmp_path / "output.zip",
        log_path=log_path,
        pipeline=FailingPipeline(),
    )

    assert report.total_files == 2
    assert report.succeeded == 1
    assert report.failed == 1
    assert report.crash_rate == 0.5
    assert _read_output_json(output_dir, "2") == []
    log_record = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert log_record["fallback"] == "[]"
    assert "RuntimeError" in log_record["error"]


def test_invalid_utf8_file_does_not_crash_batch(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    zip_path = tmp_path / "output.zip"
    log_path = tmp_path / "errors.jsonl"
    input_dir.mkdir()
    (input_dir / "1.txt").write_bytes(b"\xff\xfe\xfa")

    report = run_batch_inference(
        input_dir,
        output_dir=output_dir,
        zip_path=zip_path,
        log_path=log_path,
    )

    assert report.failed == 1
    assert report.package_validated is True
    assert _read_output_json(output_dir, "1") == []
    assert "UnicodeDecodeError" in log_path.read_text(encoding="utf-8")
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.namelist() == ["output/1.json"]


def test_expected_count_requires_numbered_files(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "1.txt").write_text("ok", encoding="utf-8")

    try:
        run_batch_inference(input_dir, zip_path=tmp_path / "output.zip", expected_count=2)
    except FileNotFoundError as exc:
        assert "2.txt" in str(exc)
    else:
        raise AssertionError("expected missing numbered input failure")


def test_default_pipeline_composes_existing_modules():
    pipeline = BatchInferencePipeline.__mro__[0]

    assert pipeline.__name__ == "BatchInferencePipeline"


def test_versioned_production_config_is_the_default_runtime_source():
    pipeline = build_pipeline_from_production_config()

    assert isinstance(pipeline.extractor, RuleBasedEntityExtractor)
    assert pipeline.linker.method == ALIAS_METHOD
    assert pipeline.linker.configs["CHẨN_ĐOÁN"].terminology == ICD10
    assert pipeline.linker.configs["CHẨN_ĐOÁN"].threshold == pytest.approx(0.5)
    assert pipeline.linker.configs["CHẨN_ĐOÁN"].max_candidates == 5
    assert pipeline.linker.configs["THUỐC"].terminology == RXNORM
    assert pipeline.linker.configs["THUỐC"].threshold == pytest.approx(0.8)
    assert pipeline.linker.configs["THUỐC"].max_candidates == 3
    production = pipeline.production_configuration_report()
    assert production is not None
    assert production["selected_configuration"] == "A"
    assert production["overrides"] == []


def test_pipeline_exposes_strict_neural_and_optional_hybrid_modes():
    neural = build_default_pipeline(
        extraction_model="neural",
        device="cpu",
        confidence_thresholds={"TRIỆU_CHỨNG": 0.25},
    )
    hybrid = build_default_pipeline(
        extraction_model="rule_neural_hybrid",
        device="cpu",
    )

    assert isinstance(neural.extractor, NeuralEntityExtractor)
    assert neural.extractor.config.confidence_thresholds == {
        "TRIỆU_CHỨNG": 0.25
    }
    assert isinstance(hybrid.extractor, HybridEntityExtractor)
    assert hybrid.extractor.fallback_on_neural_error is True


def test_pipeline_rejects_unknown_extraction_mode():
    with pytest.raises(ValueError, match="extraction_model"):
        build_default_pipeline(extraction_model="unknown")


def test_batch_report_exposes_preflight_fallback_without_linkable_entities(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "1.txt").write_text("", encoding="utf-8")
    pipeline = build_default_pipeline(
        candidate_method=COMBINED_METHOD,
        embedding_model_path=tmp_path / "missing-model",
        embedding_index_dir=tmp_path / "missing-indexes",
    )

    report = run_batch_inference(
        input_dir,
        output_dir=tmp_path / "output",
        zip_path=tmp_path / "output.zip",
        pipeline=pipeline,
    ).to_dict()["candidate_linking"]

    assert report["requested_method"] == COMBINED_METHOD
    assert report["effective_method"] == ALIAS_METHOD
    assert {
        terminology: details["status"]
        for terminology, details in report["per_terminology"].items()
    } == {ICD10: "alias_fallback", RXNORM: "alias_fallback"}
    assert set(report["fallback_reasons"]) == {ICD10, RXNORM}


def test_cross_encoder_batch_mode_falls_back_to_unchanged_alias_linker(tmp_path):
    raw_text = "Chan doan viem phoi, dung aspirin."
    pipeline = build_default_pipeline(
        candidate_method=CROSS_ENCODER_METHOD,
        embedding_model_path=tmp_path / "missing-embedding-model",
        embedding_index_dir=tmp_path / "missing-indexes",
        cross_encoder_model_path=tmp_path / "missing-cross-encoder",
        cross_encoder_device="cpu",
        cross_encoder_batch_size=2,
        cross_encoder_max_length=64,
    )

    payload = pipeline.predict(raw_text)
    report = pipeline.candidate_linking_report()

    assert isinstance(pipeline.linker, CrossEncoderCandidateLinker)
    by_text = {entity["text"]: entity for entity in payload}
    assert by_text["viem phoi"]["candidates"] == ["J18"]
    assert by_text["aspirin"]["candidates"] == ["1191"]
    assert report["requested_method"] == CROSS_ENCODER_METHOD
    assert report["effective_method"] == ALIAS_METHOD
    assert report["pool_method"] == COMBINED_METHOD
    assert report["fallback"]["used"] is True
    assert "combined retrieval unavailable" in report["fallback"]["reason"]
    assert set(report["fallback_reasons"]) == {CROSS_ENCODER_METHOD}


def test_batch_cli_preserves_per_terminology_fallback_report(tmp_path, capsys):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "1.txt").write_text("", encoding="utf-8")

    returncode = batch_cli.main(
        [
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(tmp_path / "output"),
            "--zip-path",
            str(tmp_path / "output.zip"),
            "--log-path",
            str(tmp_path / "errors.jsonl"),
            "--candidate-method",
            COMBINED_METHOD,
            "--embedding-model-path",
            str(tmp_path / "missing-model"),
            "--embedding-index-root",
            str(tmp_path / "missing-indexes"),
            "--skip-runtime-guard",
            "--no-package-validation",
        ]
    )
    captured = capsys.readouterr()
    report = json.loads(captured.out)["candidate_linking"]

    assert returncode == 0
    assert captured.err == ""
    assert report["requested_method"] == COMBINED_METHOD
    assert report["effective_method"] == ALIAS_METHOD
    assert report["per_terminology"][ICD10]["status"] == "alias_fallback"
    assert report["per_terminology"][RXNORM]["status"] == "alias_fallback"


def test_batch_cli_without_architecture_overrides_uses_production_config(
    tmp_path,
    capsys,
):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "1.txt").write_text(
        "Chan doan viem phoi, dung aspirin.",
        encoding="utf-8",
    )

    returncode = batch_cli.main(
        [
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(tmp_path / "output"),
            "--zip-path",
            str(tmp_path / "output.zip"),
            "--log-path",
            str(tmp_path / "errors.jsonl"),
            "--skip-runtime-guard",
            "--no-package-validation",
        ]
    )
    captured = capsys.readouterr()
    report = json.loads(captured.out)

    assert returncode == 0
    assert captured.err == ""
    assert report["candidate_linking"]["requested_method"] == ALIAS_METHOD
    assert report["assertion_prediction"]["requested_method"] == "rule"
    assert report["production_configuration"]["selected_configuration"] == "A"
    assert report["production_configuration"]["overrides"] == []


def test_batch_cli_auto_device_is_an_explicit_none_override(
    tmp_path,
    capsys,
    monkeypatch,
):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "1.txt").write_text("", encoding="utf-8")
    captured = {}

    def fake_builder(config_path, **overrides):
        captured["config_path"] = config_path
        captured["overrides"] = overrides
        return build_default_pipeline()

    monkeypatch.setattr(
        batch_cli,
        "build_pipeline_from_production_config",
        fake_builder,
    )

    returncode = batch_cli.main(
        [
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(tmp_path / "output"),
            "--zip-path",
            str(tmp_path / "output.zip"),
            "--log-path",
            str(tmp_path / "errors.jsonl"),
            "--model",
            "neural",
            "--device",
            "auto",
            "--skip-runtime-guard",
            "--no-package-validation",
        ]
    )
    capsys.readouterr()

    assert returncode == 0
    assert captured["overrides"]["extraction_model"] == "neural"
    assert "device" in captured["overrides"]
    assert captured["overrides"]["device"] is None


def test_batch_cli_accepts_optional_cross_encoder_runtime_arguments(tmp_path, capsys):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "1.txt").write_text("Chan doan viem phoi.", encoding="utf-8")

    returncode = batch_cli.main(
        [
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(tmp_path / "output"),
            "--zip-path",
            str(tmp_path / "output.zip"),
            "--log-path",
            str(tmp_path / "errors.jsonl"),
            "--candidate-method",
            CROSS_ENCODER_METHOD,
            "--embedding-model-path",
            str(tmp_path / "missing-embedding-model"),
            "--embedding-index-root",
            str(tmp_path / "missing-indexes"),
            "--cross-encoder-model-path",
            str(tmp_path / "missing-cross-encoder"),
            "--cross-encoder-device",
            "cpu",
            "--cross-encoder-batch-size",
            "2",
            "--cross-encoder-max-length",
            "64",
            "--skip-runtime-guard",
            "--no-package-validation",
        ]
    )
    captured = capsys.readouterr()
    report = json.loads(captured.out)["candidate_linking"]

    assert returncode == 0
    assert captured.err == ""
    assert report["requested_method"] == CROSS_ENCODER_METHOD
    assert report["effective_method"] == ALIAS_METHOD
    assert report["fallback"]["used"] is True


def test_gated_llm_batch_mode_falls_back_to_rule_when_local_model_is_missing(
    tmp_path,
):
    raw_text = "Chẩn đoán phân biệt viêm phổi."
    pipeline = build_default_pipeline(
        assertion_method="gated_llm",
        llm_model_path=tmp_path / "missing-llm",
        llm_device="cpu",
    )

    payload = pipeline.predict(raw_text)
    report = pipeline.assertion_prediction_report()

    assert payload[0]["text"] == "viêm phổi"
    assert payload[0]["assertions"] == []
    assert report["requested_method"] == "gated_llm"
    assert report["effective_method"] == "rule_fallback"
    assert report["generation_failures"] == 1
    assert report["fallback_documents"] == 1


def test_reused_pipeline_resets_assertion_report_for_each_batch(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    input_path = input_dir / "1.txt"
    input_path.write_text("Chẩn đoán phân biệt viêm phổi.", encoding="utf-8")
    pipeline = build_default_pipeline(
        assertion_method="gated_llm",
        llm_model_path=tmp_path / "missing-llm",
        llm_device="cpu",
    )

    first = run_batch_inference(
        input_dir,
        output_dir=tmp_path / "first-output",
        zip_path=tmp_path / "first.zip",
        pipeline=pipeline,
    ).to_dict()["assertion_prediction"]
    input_path.write_text("", encoding="utf-8")
    second = run_batch_inference(
        input_dir,
        output_dir=tmp_path / "second-output",
        zip_path=tmp_path / "second.zip",
        pipeline=pipeline,
    ).to_dict()["assertion_prediction"]

    assert first["documents_seen"] == 1
    assert first["generation_failures"] == 1
    assert second["documents_seen"] == 1
    assert second["eligible_entities"] == 0
    assert second["generation_failures"] == 0
    assert second["fallback_documents"] == 0


def test_batch_preserves_crlf_in_original_raw_character_offsets(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    zip_path = tmp_path / "output.zip"
    input_dir.mkdir()
    raw_text = "Dong dau\r\nChan doan viem phoi."
    (input_dir / "1.txt").write_bytes(raw_text.encode("utf-8"))

    report = run_batch_inference(
        input_dir,
        output_dir=output_dir,
        zip_path=zip_path,
    )

    assert report.failed == 0
    payload = _read_output_json(output_dir, "1")
    pneumonia = next(entity for entity in payload if entity["text"] == "viem phoi")
    start = raw_text.index("viem phoi")
    assert pneumonia["position"] == [start, start + len("viem phoi")]
    validate_submission_package(zip_path, input_dir=input_dir)
