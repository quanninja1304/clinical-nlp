import json

import pytest

from clinical_nlp.assertions import (
    GATED_LLM_ASSERTION_METHOD,
    LLM_ASSERTION_METHOD,
    AssertionFallbackError,
    LLMFallbackAssertionPredictor,
    RuleBasedAssertionPredictor,
    build_assertion_predictor,
    evaluate_assertions,
)
from clinical_nlp.llm import GenerationResult, LLMUnavailableError
from clinical_nlp.validation.official_schema import OFFICIAL_ENTITY_TYPES


SYMPTOM = OFFICIAL_ENTITY_TYPES[0]
LAB_NAME = OFFICIAL_ENTITY_TYPES[1]
DIAGNOSIS = OFFICIAL_ENTITY_TYPES[3]
MEDICATION = OFFICIAL_ENTITY_TYPES[4]


class FakeGenerator:
    model_name = "fake-local-llm"

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, system_prompt, user_prompt, *, max_new_tokens=None):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "max_new_tokens": max_new_tokens,
            }
        )
        if not self.responses:
            raise AssertionError("unexpected model call")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return GenerationResult(
            text=response,
            input_tokens=40,
            generated_tokens=12,
            latency_seconds=0.01,
            peak_vram_bytes=1234,
            model_name=self.model_name,
        )


def _entity(text, phrase, entity_type, *, occurrence=0, assertions=None, candidates=None):
    starts = []
    cursor = 0
    while True:
        found = text.find(phrase, cursor)
        if found < 0:
            break
        starts.append(found)
        cursor = found + 1
    start = starts[occurrence]
    return {
        "text": phrase,
        "position": [start, start + len(phrase)],
        "type": entity_type,
        "assertions": [] if assertions is None else assertions,
        "candidates": [] if candidates is None else candidates,
    }


def _flags(negated=False, family=False, historical=False):
    return {
        "isNegated": negated,
        "isFamily": family,
        "isHistorical": historical,
    }


def test_rule_diagnostics_are_out_of_band_and_preserve_predict_behavior():
    text = "Chẩn đoán phân biệt viêm phổi. NEUT%: 76,4."
    entities = [
        _entity(text, "viêm phổi", DIAGNOSIS, candidates=["J18"]),
        _entity(text, "NEUT%", LAB_NAME),
    ]
    predictor = RuleBasedAssertionPredictor()

    result = predictor.predict_with_diagnostics(text, entities)

    assert predictor.predict(text, entities) == list(result.entities)
    assert set(result.entities[0]) == {
        "text",
        "position",
        "type",
        "assertions",
        "candidates",
    }
    assert result.diagnostics[0].eligible is True
    assert result.diagnostics[0].confidence == 0.5
    assert result.diagnostics[0].reason == "ambiguous_scope_without_rule_cue"
    assert result.diagnostics[1].eligible is False
    assert result.diagnostics[1].confidence == 1.0


def test_gated_llm_batches_multiple_entities_once_and_excludes_lab_entities():
    text = "Chẩn đoán phân biệt viêm phổi và nghi đau đầu; NEUT%: 76,4."
    entities = [
        _entity(text, "viêm phổi", DIAGNOSIS, candidates=["J18"]),
        _entity(text, "đau đầu", SYMPTOM),
        _entity(text, "NEUT%", LAB_NAME),
    ]
    generator = FakeGenerator(
        json.dumps(
            {
                "0": _flags(negated=True),
                "1": _flags(family=True, historical=True),
            }
        )
    )
    predictor = LLMFallbackAssertionPredictor(generator)

    predicted = predictor.predict(text, entities)
    report = predictor.status_report()

    assert len(generator.calls) == 1
    request = json.loads(generator.calls[0]["user_prompt"])
    assert [item["id"] for item in request["entities"]] == ["0", "1"]
    assert all(item["text"] != "NEUT%" for item in request["entities"])
    assert predicted[0]["assertions"] == ["isNegated"]
    assert predicted[1]["assertions"] == ["isFamily", "isHistorical"]
    assert predicted[0]["position"] == entities[0]["position"]
    assert predicted[0]["candidates"] == ["J18"]
    assert predicted[2]["assertions"] == []
    assert report["eligible_entities"] == 2
    assert report["gated_entities"] == 2
    assert report["llm_calls"] == 1
    assert report["json_schema_validity_rate"] == 1.0
    assert report["fallback_invocation_rate"] == 1.0
    assert report["runtime"]["average_generated_tokens"] == 12.0
    assert report["runtime"]["peak_vram_bytes"] == 1234


def test_gated_llm_does_not_call_for_high_confidence_routine_scope():
    text = "Bệnh nhân đau đầu."
    entities = [_entity(text, "đau đầu", SYMPTOM)]
    generator = FakeGenerator()
    predictor = LLMFallbackAssertionPredictor(generator)

    predicted = predictor.predict(text, entities)

    assert generator.calls == []
    assert predicted[0]["assertions"] == []
    assert predictor.status_report()["effective_method"] == "rule"


def test_gate_uses_strictly_less_than_threshold():
    text = "Chẩn đoán phân biệt viêm phổi."
    entities = [_entity(text, "viêm phổi", DIAGNOSIS)]
    generator = FakeGenerator()
    predictor = LLMFallbackAssertionPredictor(
        generator,
        confidence_threshold=0.5,
    )

    predictor.predict(text, entities)

    assert generator.calls == []
    assert predictor.status_report()["gated_entities"] == 0


def test_llm_ablation_calls_for_all_eligible_entities():
    text = "Bệnh nhân đau đầu."
    entities = [_entity(text, "đau đầu", SYMPTOM)]
    generator = FakeGenerator(json.dumps({"0": _flags(historical=True)}))
    predictor = LLMFallbackAssertionPredictor(
        generator,
        method=LLM_ASSERTION_METHOD,
    )

    predicted = predictor.predict(text, entities)

    assert len(generator.calls) == 1
    assert predicted[0]["assertions"] == ["isHistorical"]
    assert predictor.status_report()["fallback_invocation_rate"] == 1.0


def test_id_mismatch_discards_whole_document_response_atomically():
    text = "Không sốt. Bệnh nhân đau đầu."
    entities = [
        _entity(text, "sốt", SYMPTOM),
        _entity(text, "đau đầu", SYMPTOM),
    ]
    generator = FakeGenerator(json.dumps({"0": _flags(family=True)}))
    predictor = LLMFallbackAssertionPredictor(
        generator,
        method=LLM_ASSERTION_METHOD,
    )

    predicted = predictor.predict(text, entities)
    report = predictor.status_report()

    assert predicted[0]["assertions"] == ["isNegated"]
    assert predicted[1]["assertions"] == []
    assert report["effective_method"] == "rule_fallback"
    assert report["id_integrity_failures"] == 1
    assert report["batch_id_integrity_failure_rate"] == 1.0
    assert report["fallback_documents"] == 1
    assert report["fallback_entities"] == 2


@pytest.mark.parametrize(
    "response",
    [
        '{"0":{"isNegated":1,"isFamily":false,"isHistorical":false}}',
        '{"0":{"isNegated":false,"isFamily":false}}',
        '{"0":{"isNegated":false,"isFamily":false,"isHistorical":false,"extra":false}}',
        '```json\n{"0":{"isNegated":false,"isFamily":false,"isHistorical":false}}\n```',
        '{"0":{"isNegated":false,"isFamily":false,"isHistorical":false},'
        '"0":{"isNegated":true,"isFamily":false,"isHistorical":false}}',
    ],
)
def test_malformed_json_or_flags_fall_back_and_are_measured(response):
    text = "Bệnh nhân đau đầu."
    entities = [_entity(text, "đau đầu", SYMPTOM)]
    generator = FakeGenerator(response)
    predictor = LLMFallbackAssertionPredictor(
        generator,
        method=LLM_ASSERTION_METHOD,
    )

    predicted = predictor.predict(text, entities)
    report = predictor.status_report()

    assert predicted[0]["assertions"] == []
    assert report["invalid_responses"] == 1
    assert report["schema_failures"] == 1
    assert report["json_schema_validity_rate"] == 0.0


def test_generation_error_falls_back_or_raises_in_strict_mode():
    text = "Bệnh nhân đau đầu."
    entities = [_entity(text, "đau đầu", SYMPTOM)]
    error = LLMUnavailableError("missing local model")
    predictor = LLMFallbackAssertionPredictor(
        FakeGenerator(error),
        method=LLM_ASSERTION_METHOD,
    )

    assert predictor.predict(text, entities)[0]["assertions"] == []
    assert predictor.status_report()["generation_failures"] == 1

    strict = LLMFallbackAssertionPredictor(
        FakeGenerator(error),
        method=LLM_ASSERTION_METHOD,
        fallback_on_error=False,
    )
    with pytest.raises(AssertionFallbackError, match="strict LLM assertion"):
        strict.predict(text, entities)


def test_build_assertion_predictor_keeps_rule_default_and_validates_generator():
    assert isinstance(build_assertion_predictor(), RuleBasedAssertionPredictor)
    with pytest.raises(ValueError, match="generator is required"):
        build_assertion_predictor(GATED_LLM_ASSERTION_METHOD)
    with pytest.raises(ValueError, match="method must be one of"):
        build_assertion_predictor("unknown")


def test_assertion_metrics_add_eligible_micro_macro_support_and_exact_match():
    text = "Không sốt. Tiền sử aspirin. NEUT%."
    gold_entities = [
        _entity(text, "sốt", SYMPTOM, assertions=["isNegated"]),
        _entity(text, "aspirin", MEDICATION, assertions=["isHistorical"]),
        _entity(text, "NEUT%", LAB_NAME),
    ]
    predictions = [dict(entity) for entity in gold_entities]
    predictions[1]["assertions"] = ["isFamily"]
    records = [{"id": "doc-1", "text": text, "entities": gold_entities}]

    report = evaluate_assertions(records, {"doc-1": predictions})

    assert report["items"] == 3
    assert report["assertions_score"] == pytest.approx(2 / 3)
    assert report["eligible_items"] == 2
    assert report["eligible_assertions_score"] == 0.5
    assert report["exact_match_count"] == 1
    assert report["exact_match_rate"] == 0.5
    assert report["micro"] == {
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
    }
    assert report["macro_f1"] == pytest.approx(1 / 3)
    assert report["eligible_per_label"]["isNegated"]["support"] == 1
    assert report["eligible_per_label"]["isFamily"]["support"] == 0
    assert report["eligible_per_label"]["isFamily"]["predicted_support"] == 1
    assert report["eligible_per_label"]["isHistorical"]["support"] == 1
