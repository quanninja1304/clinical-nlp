from clinical_nlp.assertions import RuleBasedAssertionPredictor, evaluate_assertions
from clinical_nlp.extraction import build_default_extractor
from clinical_nlp.extraction.metrics import load_gold_records
from clinical_nlp.validation.official_schema import (
    ASSERTION_LABELS,
    OFFICIAL_ENTITY_TYPES,
    validate_file_payload,
)


SYMPTOM = OFFICIAL_ENTITY_TYPES[0]
LAB_NAME = OFFICIAL_ENTITY_TYPES[1]
LAB_RESULT = OFFICIAL_ENTITY_TYPES[2]
DIAGNOSIS = OFFICIAL_ENTITY_TYPES[3]
MEDICATION = OFFICIAL_ENTITY_TYPES[4]


def _entity(text, start, end, entity_type, assertions=None, candidates=None):
    return {
        "text": text[start:end],
        "position": [start, end],
        "type": entity_type,
        "assertions": [] if assertions is None else assertions,
        "candidates": [] if candidates is None else candidates,
    }


def test_predicts_negated_family_and_historical_assertions():
    predictor = RuleBasedAssertionPredictor()
    text = "Me benh nhan khong dau dau. Tien su dung aspirin."
    entities = [
        _entity(text, text.index("dau dau"), text.index("dau dau") + 7, SYMPTOM),
        _entity(text, text.index("aspirin"), text.index("aspirin") + 7, MEDICATION),
    ]

    predicted = predictor.predict(text, entities)

    assert predicted[0]["assertions"] == ["isNegated", "isFamily"]
    assert predicted[1]["assertions"] == ["isHistorical"]
    validate_file_payload(predicted, raw_text=text)


def test_returns_empty_assertions_for_lab_entities():
    predictor = RuleBasedAssertionPredictor()
    text = "Khong ghi nhan NEUT%: 76,4."
    entities = [
        _entity(text, text.index("NEUT%"), text.index("NEUT%") + 5, LAB_NAME),
        _entity(text, text.index("76,4"), text.index("76,4") + 4, LAB_RESULT),
    ]

    predicted = predictor.predict(text, entities)

    assert [entity["assertions"] for entity in predicted] == [[], []]
    validate_file_payload(predicted, raw_text=text)


def test_multiple_assertions_use_deterministic_contract_order():
    predictor = RuleBasedAssertionPredictor()
    text = "Me benh nhan tien su khong dau dau."
    start = text.index("dau dau")
    entities = [_entity(text, start, start + 7, DIAGNOSIS, candidates=["R51"])]

    predicted = predictor.predict(text, entities)

    assert predicted[0]["assertions"] == list(ASSERTION_LABELS)


def test_khong_con_is_negation_not_family_context():
    predictor = RuleBasedAssertionPredictor()
    text = "Benh nhan khong con sot."
    start = text.index("sot")
    entities = [_entity(text, start, start + 3, SYMPTOM)]

    predicted = predictor.predict(text, entities)

    assert predicted[0]["assertions"] == ["isNegated"]


def test_child_family_context_uses_specific_con_phrase():
    predictor = RuleBasedAssertionPredictor()
    text = "Con trai benh nhan dau dau."
    start = text.index("dau dau")
    entities = [_entity(text, start, start + 7, SYMPTOM)]

    predicted = predictor.predict(text, entities)

    assert predicted[0]["assertions"] == ["isFamily"]


def test_preserves_entity_fields_except_assertions():
    predictor = RuleBasedAssertionPredictor()
    text = "Tien su dung aspirin."
    start = text.index("aspirin")
    entity = _entity(text, start, start + 7, MEDICATION, candidates=["1191"])

    predicted = predictor.predict(text, [entity])

    assert predicted[0]["text"] == "aspirin"
    assert predicted[0]["position"] == [start, start + 7]
    assert predicted[0]["type"] == MEDICATION
    assert predicted[0]["candidates"] == ["1191"]
    assert entity["assertions"] == []


def test_evaluation_reports_per_label_metrics_and_scope_errors():
    gold = [
        {
            "id": "r1",
            "text": "Khong sot.",
            "entities": [
                {
                    "text": "sot",
                    "position": [6, 9],
                    "type": SYMPTOM,
                    "assertions": ["isNegated"],
                    "candidates": [],
                }
            ],
        }
    ]
    predictions = {
        "r1": [
            {
                "text": "sot",
                "position": [6, 9],
                "type": SYMPTOM,
                "assertions": [],
                "candidates": [],
            }
        ]
    }

    report = evaluate_assertions(gold, predictions)

    assert report["assertions_score"] == 0.0
    assert report["per_label"]["isNegated"]["fn"] == 1
    assert report["scope_errors"]["count"] == 1


def test_seed_dev_assertion_pipeline_matches_gold_fixture():
    extractor = build_default_extractor()
    predictor = RuleBasedAssertionPredictor()
    records = load_gold_records(splits=("seed", "dev"))
    predictions = {
        str(record["id"]): predictor.predict(
            str(record["text"]),
            extractor.extract(str(record["text"])),
        )
        for record in records
    }

    report = evaluate_assertions(records, predictions)

    assert report["assertions_score"] == 1.0
    assert report["scope_errors"]["count"] == 0
    for label in ASSERTION_LABELS:
        assert report["per_label"][label]["f1"] == 1.0
