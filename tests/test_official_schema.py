import json
import zipfile

import pytest

from clinical_nlp.validation.official_schema import (
    ValidationError,
    validate_file_payload,
    validate_submission_package,
)


def _entity(raw_text, span_text, entity_type="TRIỆU_CHỨNG", **overrides):
    start = raw_text.index(span_text)
    entity = {
        "text": span_text,
        "position": [start, start + len(span_text)],
        "type": entity_type,
        "assertions": [],
        "candidates": [],
    }
    entity.update(overrides)
    return entity


def _assert_invalid(payload, raw_text=None):
    with pytest.raises(ValidationError) as exc_info:
        validate_file_payload(payload, raw_text=raw_text)
    return str(exc_info.value)


def test_valid_entity_payload_accepts_required_schema():
    raw_text = "Bệnh nhân đau đầu và uống paracetamol."
    payload = [_entity(raw_text, "đau đầu")]

    assert validate_file_payload(payload, raw_text=raw_text) == payload


def test_file_payload_must_be_json_array():
    message = _assert_invalid({"entities": []})

    assert "$: payload must be a JSON array" in message


def test_missing_required_field_is_rejected():
    raw_text = "Bệnh nhân đau đầu."
    entity = _entity(raw_text, "đau đầu")
    entity.pop("candidates")

    message = _assert_invalid([entity], raw_text=raw_text)

    assert "$[0].candidates: missing required field" in message


def test_unknown_entity_field_is_rejected():
    raw_text = "Bệnh nhân đau đầu."
    entity = _entity(raw_text, "đau đầu", normalized_text="dau dau")

    message = _assert_invalid([entity], raw_text=raw_text)

    assert "$[0].normalized_text: unknown field" in message


def test_wrong_field_type_is_rejected():
    raw_text = "Bệnh nhân đau đầu."
    entity = _entity(raw_text, "đau đầu", position=("not", "a-json-array"))

    message = _assert_invalid([entity], raw_text=raw_text)

    assert "$[0].position: must be a JSON array" in message


def test_invalid_entity_type_is_rejected():
    raw_text = "Bệnh nhân đau đầu."
    entity = _entity(raw_text, "đau đầu", entity_type="BỆNH_LÝ")

    message = _assert_invalid([entity], raw_text=raw_text)

    assert "$[0].type: must be one of:" in message


def test_invalid_assertion_label_is_rejected():
    raw_text = "Bệnh nhân không đau đầu."
    entity = _entity(raw_text, "đau đầu", assertions=["isCurrent"])

    message = _assert_invalid([entity], raw_text=raw_text)

    assert "$[0].assertions[0]: must be one of:" in message


def test_assertions_are_rejected_for_lab_entities():
    raw_text = "NEUT%: 76,4"
    entity = _entity(
        raw_text,
        "NEUT%",
        entity_type="TÊN_XÉT_NGHIỆM",
        assertions=["isNegated"],
    )

    message = _assert_invalid([entity], raw_text=raw_text)

    assert "$[0].assertions: must be [] for test-name and test-result entity types" in message


def test_assertions_must_be_unique_and_in_deterministic_order():
    raw_text = "Bệnh nhân đau đầu."
    wrong_order = _entity(
        raw_text,
        "đau đầu",
        assertions=["isHistorical", "isNegated"],
    )
    duplicate = _entity(raw_text, "đau đầu", assertions=["isNegated", "isNegated"])

    wrong_order_message = _assert_invalid([wrong_order], raw_text=raw_text)
    duplicate_message = _assert_invalid([duplicate], raw_text=raw_text)

    assert "$[0].assertions: must use deterministic assertion order" in wrong_order_message
    assert "$[0].assertions[1]: duplicate assertion label" in duplicate_message


def test_candidates_on_non_linkable_type_are_rejected():
    raw_text = "Bệnh nhân đau đầu."
    entity = _entity(raw_text, "đau đầu", candidates=["R51"])

    message = _assert_invalid([entity], raw_text=raw_text)

    assert "$[0].candidates: must be [] unless type is CHẨN_ĐOÁN or THUỐC" in message


def test_candidate_codes_must_be_non_empty_strings_and_unique():
    raw_text = "Chẩn đoán viêm phổi."
    entity = _entity(
        raw_text,
        "viêm phổi",
        entity_type="CHẨN_ĐOÁN",
        candidates=["J18", "", "J18", 18],
    )

    message = _assert_invalid([entity], raw_text=raw_text)

    assert "$[0].candidates[1]: code must not be empty" in message
    assert "$[0].candidates[2]: duplicate candidate code" in message
    assert "$[0].candidates[3]: must be a string code" in message


def test_end_offset_is_exclusive():
    raw_text = "abcd ef"
    valid = [
        {
            "text": "bcd",
            "position": [1, 4],
            "type": "TRIỆU_CHỨNG",
            "assertions": [],
            "candidates": [],
        }
    ]

    assert validate_file_payload(valid, raw_text=raw_text) == valid

    inclusive_end = [{**valid[0], "position": [1, 3]}]
    message = _assert_invalid(inclusive_end, raw_text=raw_text)

    assert "must equal raw_text[start:end] using end-exclusive offsets" in message


def test_text_must_match_raw_text_slice():
    raw_text = "Bệnh nhân đau đầu."
    entity = _entity(raw_text, "đau đầu", text="đau bụng")

    message = _assert_invalid([entity], raw_text=raw_text)

    assert "$[0].text: must equal raw_text[start:end]" in message


def test_submission_package_accepts_output_directory_shape(tmp_path):
    raw_text = "Bệnh nhân đau đầu."
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "1.txt").write_text(raw_text, encoding="utf-8")

    zip_path = tmp_path / "output.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(
            "output/1.json",
            json.dumps([_entity(raw_text, "đau đầu")], ensure_ascii=False),
        )

    validate_submission_package(zip_path, input_dir=input_dir)


def test_submission_package_rejects_files_outside_output_directory(tmp_path):
    zip_path = tmp_path / "output.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("1.json", "[]")

    with pytest.raises(ValidationError) as exc_info:
        validate_submission_package(zip_path)

    assert "1.json: archive files must match output/*.json" in str(exc_info.value)


def test_submission_package_requires_exact_json_names_when_input_dir_is_available(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "1.txt").write_text("", encoding="utf-8")
    (input_dir / "2.txt").write_text("", encoding="utf-8")

    zip_path = tmp_path / "output.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("output/1.json", "[]")
        archive.writestr("output/3.json", "[]")

    with pytest.raises(ValidationError) as exc_info:
        validate_submission_package(zip_path, input_dir=input_dir)

    message = str(exc_info.value)
    assert "output/2.json: missing JSON output for input file" in message
    assert "output/3.json: extra JSON output without input file" in message
