import math

import pytest

from clinical_nlp.llm import (
    GenerationResult,
    LLMUnavailableError,
    LocalTransformersLLM,
    StrictJSONError,
    parse_strict_json_object,
)


def test_strict_json_parser_accepts_one_compact_object():
    payload = parse_strict_json_object(
        ' {"e0":{"isNegated":true,"isFamily":false}}\n'
    )

    assert payload == {
        "e0": {"isNegated": True, "isFamily": False},
    }


@pytest.mark.parametrize(
    "response",
    (
        "",
        "[]",
        "```json\n{}\n```",
        "{} commentary",
        "before {}",
        '{"e0":1,"e0":2}',
        '{"value":NaN}',
        '<think>hidden</think>{}',
    ),
)
def test_strict_json_parser_rejects_non_object_commentary_duplicates_and_reasoning(
    response,
):
    with pytest.raises(StrictJSONError):
        parse_strict_json_object(response)


def test_generation_result_exposes_milliseconds_without_rounding():
    result = GenerationResult(
        text="{}",
        input_tokens=10,
        generated_tokens=2,
        latency_seconds=0.0125,
        peak_vram_bytes=123,
        model_name="fixture",
    )

    assert math.isclose(result.latency_milliseconds, 12.5)


def test_local_backend_fails_closed_when_checkpoint_is_missing(tmp_path):
    backend = LocalTransformersLLM(tmp_path / "missing", device="cpu")

    with pytest.raises(LLMUnavailableError, match="does not exist"):
        backend.load()
