import json

import pytest

from clinical_nlp.linking import CandidateScore
from clinical_nlp.linking.candidate_set import DIAGNOSIS, MEDICATION
from clinical_nlp.llm import (
    GenerationResult,
    LLMFixedPoolReranker,
    LLMRerankingInputError,
    LLMRerankingResponseError,
)
from clinical_nlp.terminology import ICD10, RXNORM, build_default_terminology_indexes


class FixtureGenerator:
    model_name = "fixture-local-llm"

    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate(self, system_prompt, user_prompt, *, max_new_tokens=None):
        self.calls.append((system_prompt, user_prompt, max_new_tokens))
        text = self.response() if callable(self.response) else self.response
        return GenerationResult(
            text=text,
            input_tokens=100,
            generated_tokens=20,
            latency_seconds=0.025,
            peak_vram_bytes=1024,
            model_name=self.model_name,
        )


def _entity(raw_text, mention, entity_type, *, assertions=None):
    start = raw_text.index(mention)
    return {
        "text": mention,
        "position": [start, start + len(mention)],
        "type": entity_type,
        "assertions": list(assertions or ()),
        "candidates": [],
    }


def _candidate(code, terminology, score=1.0):
    return CandidateScore(
        code=code,
        score=score,
        terminology=terminology,
        evidence=f"fixture:{code}",
    )


def _reranker(response, **kwargs):
    generator = FixtureGenerator(response)
    return (
        LLMFixedPoolReranker(
            generator,
            build_default_terminology_indexes(),
            **kwargs,
        ),
        generator,
    )


def test_one_document_call_uses_opaque_ids_and_maps_only_supplied_objects():
    raw_text = "Chẩn đoán viêm phổi. Dùng aspirin."
    diagnosis = _entity(raw_text, "viêm phổi", DIAGNOSIS)
    medication = _entity(raw_text, "aspirin", MEDICATION)
    j18 = _candidate("J18", ICD10, 0.9)
    r51 = _candidate("R51", ICD10, 0.5)
    aspirin = _candidate("1191", RXNORM)
    response = json.dumps(
        {
            "e0": {"ranking": ["c1", "c0"], "selected": ["c1"]},
            "e1": {"ranking": ["c0"], "selected": ["c0"]},
        }
    )
    reranker, generator = _reranker(response)

    result = reranker.rerank_document(
        raw_text,
        ((medication, (aspirin,)), (diagnosis, (r51, j18))),
    )

    assert len(generator.calls) == 1
    assert result.called is True
    by_key = {row.entity_key: row for row in result.entities}
    diagnosis_result = by_key[
        (*diagnosis["position"], DIAGNOSIS)
    ]
    medication_result = by_key[
        (*medication["position"], MEDICATION)
    ]
    # Candidate IDs are assigned to code-sorted supplied objects. The model
    # output contains no terminology code and cannot instantiate a new score.
    assert diagnosis_result.ranked_codes == ("R51", "J18")
    assert diagnosis_result.selected_codes == ("R51",)
    assert diagnosis_result.ranked_candidates[0] is r51
    assert diagnosis_result.ranked_candidates[1] is j18
    assert medication_result.selected_candidates == (aspirin,)

    system_prompt, user_prompt, max_new_tokens = generator.calls[0]
    assert "one JSON object" in system_prompt
    assert "e0" in user_prompt and "e1" in user_prompt
    assert "mention_and_context" in user_prompt
    assert "preferred_name" in user_prompt
    assert max_new_tokens == 512


def test_prompt_and_opaque_id_mapping_are_deterministic_across_input_order():
    raw_text = "Chẩn đoán viêm phổi. Dùng aspirin."
    diagnosis = _entity(raw_text, "viêm phổi", DIAGNOSIS)
    medication = _entity(raw_text, "aspirin", MEDICATION)
    diagnosis_pool = (
        _candidate("R51", ICD10, 0.5),
        _candidate("J18", ICD10, 0.9),
    )
    medication_pool = (_candidate("1191", RXNORM),)
    response = json.dumps(
        {
            "e0": {"ranking": ["c0", "c1"], "selected": ["c0"]},
            "e1": {"ranking": ["c0"], "selected": []},
        }
    )
    first, first_generator = _reranker(response)
    second, second_generator = _reranker(response)

    first.rerank_document(
        raw_text,
        ((diagnosis, diagnosis_pool), (medication, medication_pool)),
    )
    second.rerank_document(
        raw_text,
        ((medication, medication_pool), (diagnosis, tuple(reversed(diagnosis_pool)))),
    )

    assert first_generator.calls[0][1] == second_generator.calls[0][1]


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ({}, "entity_id_integrity"),
        (
            {
                "e0": {"ranking": ["c0", "c1"], "selected": []},
                "e9": {"ranking": [], "selected": []},
            },
            "entity_id_integrity",
        ),
        (
            {"e0": {"ranking": ["c0", "c0"], "selected": ["c0"]}},
            "candidate_id_integrity",
        ),
        (
            {"e0": {"ranking": ["c0", "c9"], "selected": ["c0"]}},
            "candidate_id_integrity",
        ),
        (
            {"e0": {"ranking": ["c0", "c1"], "selected": ["c9"]}},
            "candidate_id_integrity",
        ),
        (
            {"e0": {"ranking": ["c0", "c1"], "selected": ["c0", "c0"]}},
            "candidate_id_integrity",
        ),
        (
            {"e0": {"ranking": ["c0", "c1"], "selected": ["c1", "c0"]}},
            "invalid_entity_result",
        ),
        (
            {
                "e0": {
                    "ranking": ["c0", "c1"],
                    "selected": [],
                    "comment": "looks good",
                }
            },
            "invalid_entity_result",
        ),
        (
            {"e0": {"ranking": [0, 1], "selected": []}},
            "invalid_entity_result",
        ),
    ],
)
def test_response_integrity_rejects_missing_extra_invented_and_malformed_ids(
    payload,
    code,
):
    raw_text = "Chẩn đoán viêm phổi."
    diagnosis = _entity(raw_text, "viêm phổi", DIAGNOSIS)
    pool = (_candidate("J18", ICD10), _candidate("R51", ICD10))
    reranker, _ = _reranker(json.dumps(payload))

    with pytest.raises(LLMRerankingResponseError) as captured:
        reranker.rerank_document(raw_text, ((diagnosis, pool),))

    assert captured.value.code == code
    report = reranker.status_report()
    assert report["documents"]["succeeded"] == 0
    assert report["validity"]["invalid_responses"] == 1


def test_selection_count_is_bounded_and_never_truncated_silently():
    raw_text = "Dùng aspirin."
    medication = _entity(raw_text, "aspirin", MEDICATION)
    pool = (
        _candidate("1191", RXNORM),
        _candidate("161", RXNORM),
    )
    response = json.dumps(
        {"e0": {"ranking": ["c0", "c1"], "selected": ["c0", "c1"]}}
    )
    reranker, _ = _reranker(response, max_candidates={ICD10: 1, RXNORM: 1})

    with pytest.raises(
        LLMRerankingResponseError,
        match="exceeds maximum 1",
    ):
        reranker.rerank_document(raw_text, ((medication, pool),))


def test_late_invalid_entity_rejects_whole_document_atomically():
    raw_text = "Chẩn đoán viêm phổi. Dùng aspirin."
    diagnosis = _entity(raw_text, "viêm phổi", DIAGNOSIS)
    medication = _entity(raw_text, "aspirin", MEDICATION)
    response = json.dumps(
        {
            "e0": {"ranking": ["c0"], "selected": ["c0"]},
            "e1": {"ranking": ["c9"], "selected": []},
        }
    )
    reranker, _ = _reranker(response)

    with pytest.raises(LLMRerankingResponseError):
        reranker.rerank_document(
            raw_text,
            (
                (diagnosis, (_candidate("J18", ICD10),)),
                (medication, (_candidate("1191", RXNORM),)),
            ),
        )

    report = reranker.status_report()
    assert report["documents"]["attempted"] == 1
    assert report["documents"]["succeeded"] == 0
    assert report["validity"]["schema_valid_responses"] == 0


@pytest.mark.parametrize(
    "response",
    [
        '```json\n{"e0":{"ranking":["c0"],"selected":[]}}\n```',
        '{"e0":{"ranking":["c0"],"selected":[]}} commentary',
        '<think>secret</think>{"e0":{"ranking":["c0"],"selected":[]}}',
    ],
)
def test_strict_json_rejects_markdown_commentary_and_reasoning(response):
    raw_text = "Chẩn đoán viêm phổi."
    diagnosis = _entity(raw_text, "viêm phổi", DIAGNOSIS)
    reranker, _ = _reranker(response)

    with pytest.raises(LLMRerankingResponseError) as captured:
        reranker.rerank_document(
            raw_text,
            ((diagnosis, (_candidate("J18", ICD10),)),),
        )

    assert captured.value.code == "invalid_json"
    report = reranker.status_report()
    assert report["validity"]["json_validity_rate"] == 0.0


def test_empty_pools_skip_generation_and_return_deterministic_empty_results():
    raw_text = "Không có chẩn đoán."
    diagnosis = _entity(raw_text, "chẩn đoán", DIAGNOSIS)
    reranker, generator = _reranker("not used")

    result = reranker.rerank_document(raw_text, ((diagnosis, ()),))

    assert result.called is False
    assert result.selected_codes_by_key() == {
        (*diagnosis["position"], DIAGNOSIS): [],
    }
    assert generator.calls == []
    assert reranker.status_report()["documents"]["without_candidates"] == 1


def test_pool_validation_rejects_duplicate_and_cross_terminology_candidates():
    raw_text = "Chẩn đoán viêm phổi."
    diagnosis = _entity(raw_text, "viêm phổi", DIAGNOSIS)
    reranker, generator = _reranker("not used")
    j18 = _candidate("J18", ICD10)

    with pytest.raises(LLMRerankingInputError, match="duplicate code"):
        reranker.rerank_document(raw_text, ((diagnosis, (j18, j18)),))
    with pytest.raises(LLMRerankingInputError, match="crosses terminology"):
        reranker.rerank_document(
            raw_text,
            ((diagnosis, (_candidate("1191", RXNORM),)),),
        )

    assert generator.calls == []


def test_status_report_tracks_runtime_and_integrity_rates_and_can_reset():
    raw_text = "Chẩn đoán viêm phổi."
    diagnosis = _entity(raw_text, "viêm phổi", DIAGNOSIS)
    pool = (_candidate("J18", ICD10),)
    responses = iter(
        (
            json.dumps(
                {"e0": {"ranking": ["c0"], "selected": ["c0"]}}
            ),
            json.dumps(
                {"e9": {"ranking": ["c0"], "selected": ["c0"]}}
            ),
        )
    )
    reranker, _ = _reranker(lambda: next(responses))

    reranker.rerank_document(raw_text, ((diagnosis, pool),))
    with pytest.raises(LLMRerankingResponseError):
        reranker.rerank_document(raw_text, ((diagnosis, pool),))

    report = reranker.status_report()
    assert report["documents"] == {
        "attempted": 2,
        "succeeded": 1,
        "without_candidates": 0,
        "generation_failures": 0,
    }
    assert report["validity"]["json_validity_rate"] == 1.0
    assert report["validity"]["schema_validity_rate"] == 0.5
    assert report["validity"]["batch_id_integrity_failure_rate"] == 0.5
    assert report["runtime"]["average_generated_tokens"] == 20.0
    assert report["runtime"]["latency_p50_ms"] == 25.0
    assert report["runtime"]["latency_p95_ms"] == 25.0
    assert report["runtime"]["peak_vram_bytes"] == 1024

    reranker.reset_status()
    assert reranker.status_report()["documents"]["attempted"] == 0
