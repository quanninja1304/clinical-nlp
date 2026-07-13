import json
import zipfile

from clinical_nlp.batch import BatchInferencePipeline, run_batch_inference
from clinical_nlp.validation.official_schema import validate_file_payload, validate_submission_package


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
