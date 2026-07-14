from clinical_nlp.extraction import (
    build_default_extractor,
    detect_section_cues,
    evaluate_exact_component,
    evaluate_extraction,
    extract_lab_prepass_entities,
    section_cue_at,
)
from clinical_nlp.extraction.metrics import load_gold_records
from clinical_nlp.validation.official_schema import OFFICIAL_ENTITY_TYPES, validate_file_payload


SYMPTOM = OFFICIAL_ENTITY_TYPES[0]
LAB_NAME = OFFICIAL_ENTITY_TYPES[1]
LAB_RESULT = OFFICIAL_ENTITY_TYPES[2]
DIAGNOSIS = OFFICIAL_ENTITY_TYPES[3]
MEDICATION = OFFICIAL_ENTITY_TYPES[4]


def test_extracts_all_five_entity_types_with_raw_offsets():
    extractor = build_default_extractor()
    text = (
        "Chan doan viem phoi, dau dau. "
        "NEUT%: 76,4, glucose mau 7 mmol/L, dung aspirin."
    )

    entities = extractor.extract(text)
    by_text = {entity["text"]: entity for entity in entities}

    assert by_text["viem phoi"]["type"] == DIAGNOSIS
    assert by_text["dau dau"]["type"] == SYMPTOM
    assert by_text["NEUT%"]["type"] == LAB_NAME
    assert by_text["76,4"]["type"] == LAB_RESULT
    assert by_text["aspirin"]["type"] == MEDICATION
    validate_file_payload(entities, raw_text=text)


def test_lab_prepass_handles_public_style_explanation_value_patterns():
    text = (
        "1. Kết quả xét nghiệm\n"
        "ast (aspartate aminotransferase) là 319. "
        "cea (kháng nguyên ung thư phôi) tăng nhẹ lên 4.9."
    )

    entities = extract_lab_prepass_entities(text)
    by_text = {entity["text"]: entity for entity in entities}

    assert by_text["ast"]["type"] == LAB_NAME
    assert by_text["319"]["type"] == LAB_RESULT
    assert by_text["cea"]["type"] == LAB_NAME
    assert by_text["4.9"]["type"] == LAB_RESULT
    validate_file_payload(entities, raw_text=text)


def test_section_cues_are_fuzzy_matched_from_numbered_headers():
    text = (
        "1. Bệnh sử hin tại\n"
        "Bệnh nhân đau đầu.\n"
        "2. Kết quả xét nghiệm\n"
        "NEUT%: 76,4."
    )

    cues = detect_section_cues(text)

    assert [cue.label for cue in cues] == ["current_history", "labs"]
    assert section_cue_at(text, text.index("NEUT%")).label == "labs"


def test_current_history_section_beats_generic_history():
    current_history_text = (
        "1. Ti\u1ec1n s\u1eed b\u1ec7nh hi\u1ec7n t\u1ea1i\n"
        "B\u1ec7nh nh\u00e2n \u0111au \u0111\u1ea7u."
    )
    generic_history_text = "1. Ti\u1ec1n s\u1eed b\u1ec7nh\nB\u1ec7nh nh\u00e2n \u1ed5n."
    family_history_text = (
        "1. Ti\u1ec1n s\u1eed gia \u0111\u00ecnh\n"
        "M\u1eb9 c\u00f3 \u0111\u00e1i th\u00e1o \u0111\u01b0\u1eddng."
    )

    assert detect_section_cues(current_history_text)[0].label == "current_history"
    assert detect_section_cues(generic_history_text)[0].label == "history"
    assert detect_section_cues(family_history_text)[0].label == "family_history"


def test_public_style_task_examples_extract_with_sections_and_offsets():
    extractor = build_default_extractor()
    text = (
        "1. Bệnh sử hiện tại\n"
        "Chẩn đoán bệnh trào ngược dạ dày - thực quản.\n"
        "2. Thuốc trước khi nhập viện\n"
        "Dùng Chlorpheniramine 4mg po bid và Capsaicin."
    )

    entities = extractor.extract(text)
    by_text = {entity["text"]: entity for entity in entities}

    assert by_text["bệnh trào ngược dạ dày - thực quản"]["type"] == DIAGNOSIS
    assert by_text["Chlorpheniramine"]["type"] == MEDICATION
    assert by_text["Capsaicin"]["type"] == MEDICATION
    validate_file_payload(entities, raw_text=text)


def test_does_not_emit_patient_or_relation_entities():
    extractor = build_default_extractor()
    text = "Benh nhan dau dau lien quan aspirin."

    entities = extractor.extract(text)

    assert {entity["text"] for entity in entities} == {"dau dau", "aspirin"}


def test_diagnosis_context_combines_adjacent_icd_terms():
    extractor = build_default_extractor()
    text = "Chan doan phan biet viem phoi dau dau."

    entities = extractor.extract(text)

    assert entities == [
        {
            "text": "viem phoi dau dau",
            "position": [20, 37],
            "type": DIAGNOSIS,
            "assertions": [],
            "candidates": [],
        }
    ]


def test_non_diagnosis_context_keeps_headache_as_symptom():
    extractor = build_default_extractor()
    text = "Benh nhan dau dau."

    entities = extractor.extract(text)

    assert entities == [
        {
            "text": "dau dau",
            "position": [10, 17],
            "type": SYMPTOM,
            "assertions": [],
            "candidates": [],
        }
    ]


def test_evaluation_reports_metrics_and_safety_floor():
    extractor = build_default_extractor()
    records = load_gold_records(splits=("seed", "dev"))
    predictions = {str(record["id"]): extractor.extract(record["text"]) for record in records}

    report = evaluate_extraction(records, predictions)

    assert report["macro_f1"] >= 0.4
    assert report["safety_floor"]["passed"] is True
    assert set(report["per_type"]) == set(OFFICIAL_ENTITY_TYPES)
    assert "false_positive_rate" in report["per_type"][SYMPTOM]
    assert "high_risk_type_confusions" in report


def test_evaluation_reports_lab_prepass_component_metrics():
    records = load_gold_records(splits=("seed", "dev"))
    predictions = {
        str(record["id"]): extract_lab_prepass_entities(record["text"])
        for record in records
    }

    report = evaluate_exact_component(
        records,
        predictions,
        entity_types=(LAB_NAME, LAB_RESULT),
    )

    assert report["entity_types"] == [LAB_NAME, LAB_RESULT]
    assert report["recall"] == 1.0
    assert report["precision"] == 1.0



def test_evaluation_separates_boundary_and_type_errors():
    records = [
        {
            "id": "r1",
            "text": "abc def",
            "entities": [
                {
                    "text": "abc",
                    "position": [0, 3],
                    "type": SYMPTOM,
                    "assertions": [],
                    "candidates": [],
                },
                {
                    "text": "def",
                    "position": [4, 7],
                    "type": LAB_NAME,
                    "assertions": [],
                    "candidates": [],
                },
            ],
        }
    ]
    predictions = {
        "r1": [
            {
                "text": "abc ",
                "position": [0, 4],
                "type": SYMPTOM,
                "assertions": [],
                "candidates": [],
            },
            {
                "text": "def",
                "position": [4, 7],
                "type": LAB_RESULT,
                "assertions": [],
                "candidates": [],
            },
        ]
    }

    report = evaluate_extraction(records, predictions)

    assert report["boundary_errors"]["count"] == 1
    assert report["type_confusions"][f"{LAB_NAME} -> {LAB_RESULT}"] == 1
    assert report["high_risk_type_confusions"][f"{LAB_NAME} -> {LAB_RESULT}"] == 1
    assert report["type_confusion_rate"] == {
        "confusions": 1,
        "exact_boundary_comparisons": 1,
        "rate": 1.0,
    }
    lab_pair = f"{LAB_NAME} <-> {LAB_RESULT}"
    assert report["high_risk_type_confusion_rates"][lab_pair] == {
        "confusions": 1,
        "opportunities": 1,
        "rate": 1.0,
    }


def test_evaluation_confusion_rate_counts_correct_pair_opportunities():
    text = "NEUT% 76,4"
    records = [
        {
            "id": "r1",
            "text": text,
            "entities": [
                {
                    "text": "NEUT%",
                    "position": [0, 5],
                    "type": LAB_NAME,
                    "assertions": [],
                    "candidates": [],
                },
                {
                    "text": "76,4",
                    "position": [6, 10],
                    "type": LAB_RESULT,
                    "assertions": [],
                    "candidates": [],
                },
            ],
        }
    ]
    predictions = {
        "r1": [
            records[0]["entities"][0],
            records[0]["entities"][1] | {"type": LAB_NAME},
        ]
    }

    report = evaluate_extraction(records, predictions)

    lab_pair = f"{LAB_NAME} <-> {LAB_RESULT}"
    assert report["high_risk_type_confusion_rates"][lab_pair] == {
        "confusions": 1,
        "opportunities": 2,
        "rate": 0.5,
    }
