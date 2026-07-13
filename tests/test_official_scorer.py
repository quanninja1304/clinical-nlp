import math

import pytest

from clinical_nlp.evaluation.official_scorer import (
    jaccard_similarity,
    score_documents,
    score_entities,
    word_error_similarity,
)
from clinical_nlp.validation.official_schema import OFFICIAL_ENTITY_TYPES, ValidationError


SYMPTOM = OFFICIAL_ENTITY_TYPES[0]
DIAGNOSIS = OFFICIAL_ENTITY_TYPES[3]
MEDICATION = OFFICIAL_ENTITY_TYPES[4]


def _entity(text, entity_type=SYMPTOM, assertions=None, candidates=None):
    return {
        "text": text,
        "position": [0, len(text)],
        "type": entity_type,
        "assertions": [] if assertions is None else assertions,
        "candidates": [] if candidates is None else candidates,
    }


def test_exact_match_scores_one():
    gold = [_entity("headache")]
    predicted = [_entity("headache")]

    result = score_entities(gold, predicted).to_dict()

    assert result["text_score"] == 1.0
    assert result["assertions_score"] == 1.0
    assert result["candidates_score"] == 1.0
    assert result["final_score"] == 1.0
    assert result["matched"] == 1


def test_wrong_type_gets_zero_credit_and_type_confusion():
    gold = [_entity("pneumonia", DIAGNOSIS, candidates=["J18"])]
    predicted = [_entity("pneumonia", SYMPTOM)]

    result = score_entities(gold, predicted).to_dict()

    assert result["final_score"] == 0.0
    assert result["matched"] == 0
    assert result["missed"] == 1
    assert result["extra"] == 1
    assert result["type_confusions"] == 1
    assert result["per_type"][DIAGNOSIS]["missed"] == 1
    assert result["per_type"][SYMPTOM]["extra"] == 1


def test_same_type_text_mismatch_uses_wer_style_score():
    gold = [_entity("severe chest pain")]
    predicted = [_entity("chest pain")]

    result = score_entities(gold, predicted).to_dict()

    assert math.isclose(result["text_score"], 2 / 3)
    assert result["assertions_score"] == 1.0
    assert result["candidates_score"] == 1.0
    assert math.isclose(result["final_score"], 0.3 * (2 / 3) + 0.3 + 0.4)


def test_empty_assertions_are_a_perfect_assertion_match():
    gold = [_entity("fever", assertions=[])]
    predicted = [_entity("fever", assertions=[])]

    result = score_entities(gold, predicted).to_dict()

    assert result["assertions_score"] == 1.0


def test_multi_code_candidates_use_jaccard_similarity():
    gold = [_entity("asthma", DIAGNOSIS, candidates=["J45", "J46"])]
    predicted = [_entity("asthma", DIAGNOSIS, candidates=["J46", "J47"])]

    result = score_entities(gold, predicted).to_dict()

    assert result["candidates_score"] == 1 / 3
    assert math.isclose(result["final_score"], 0.3 + 0.3 + (0.4 / 3))


def test_extra_predicted_candidate_code_reduces_candidate_score():
    gold = [_entity("aspirin", MEDICATION, candidates=["1191", "161"])]
    predicted = [_entity("aspirin", MEDICATION, candidates=["1191", "161", "999"])]

    result = score_entities(gold, predicted).to_dict()

    assert result["candidates_score"] == 2 / 3
    assert math.isclose(result["final_score"], 0.3 + 0.3 + (0.4 * 2 / 3))


def test_candidate_score_is_weighted_by_gold_candidate_count():
    gold = {
        "1": [
            _entity("asthma", DIAGNOSIS, candidates=["J45", "J46"]),
            _entity("flu", DIAGNOSIS, candidates=["J10"]),
        ]
    }
    predicted = {
        "1": [
            _entity("asthma", DIAGNOSIS, candidates=["J45", "J46"]),
            _entity("flu", DIAGNOSIS, candidates=["J11"]),
        ]
    }

    result = score_documents(gold, predicted).to_dict()

    assert result["candidates_score"] == 2 / 3
    assert result["modules"]["candidates"]["weight"] == 3


def test_missed_multi_code_gold_entity_increases_candidate_weight():
    gold = {
        "1": [
            _entity("asthma", DIAGNOSIS, candidates=["J45", "J46"]),
            _entity("hypertension", DIAGNOSIS, candidates=["I10", "I11"]),
        ]
    }
    predicted = {"1": [_entity("asthma", DIAGNOSIS, candidates=["J45", "J46"])]}

    result = score_documents(gold, predicted).to_dict()

    assert result["candidates_score"] == 0.5
    assert result["modules"]["candidates"]["weight"] == 4
    assert result["missed"] == 1


def test_wer_style_text_similarity_allows_partial_credit():
    assert math.isclose(
        word_error_similarity("severe chest pain", "chest pain"),
        2 / 3,
    )


def test_reports_per_type_and_per_module_breakdowns():
    gold = {"1": [_entity("headache")]}
    predicted = {"1": [_entity("headache")]}

    result = score_documents(gold, predicted).to_dict()

    assert set(result["per_type"]) == set(OFFICIAL_ENTITY_TYPES)
    assert result["per_type"][SYMPTOM]["matched"] == 1
    assert result["modules"]["text"]["score"] == 1.0
    assert result["documents"]["1"]["final_score"] == 1.0


def test_jaccard_empty_empty_is_one():
    assert jaccard_similarity([], []) == 1.0


def test_invalid_gold_payload_is_rejected_before_scoring():
    gold = [_entity("fever") | {"type": "INVALID"}]
    predicted = [_entity("fever")]

    with pytest.raises(ValidationError):
        score_entities(gold, predicted)


def test_invalid_predicted_payload_is_rejected_before_scoring():
    gold = [_entity("fever")]
    predicted = [_entity("fever") | {"candidates": ["A", "A"]}]

    with pytest.raises(ValidationError):
        score_entities(gold, predicted)
