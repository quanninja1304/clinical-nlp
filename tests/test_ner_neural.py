from __future__ import annotations

import sys
from dataclasses import dataclass
from types import ModuleType

import pytest

from clinical_nlp.extraction import (
    BIO_LABELS,
    ID_TO_LABEL,
    LABEL_TO_ID,
    DecodedSpan,
    FallbackEntityExtractor,
    HybridEntityExtractor,
    NeuralEntityExtractor,
    NeuralNERConfig,
    align_entities_to_bio_labels,
    decode_bio_spans,
    decoded_spans_to_entities,
    load_local_ner_components,
    merge_sliding_window_spans,
)
from clinical_nlp.validation.official_schema import (
    OFFICIAL_ENTITY_TYPES,
    validate_file_payload,
)


SYMPTOM, LAB_NAME, LAB_RESULT, DIAGNOSIS, MEDICATION = OFFICIAL_ENTITY_TYPES


def _entity(text, surface, entity_type):
    start = text.index(surface)
    return {
        "text": surface,
        "position": [start, start + len(surface)],
        "type": entity_type,
        "assertions": [],
        "candidates": [],
    }


def _logits(*label_ids):
    return [
        [10.0 if index == label_id else -10.0 for index in range(len(BIO_LABELS))]
        for label_id in label_ids
    ]


def _weak_logits(label_id):
    """Return a uniquely winning label with deliberately low confidence."""

    return [0.1 if index == label_id else 0.0 for index in range(len(BIO_LABELS))]


class FakeTokenizer:
    is_fast = True

    def __init__(self, encoded):
        self.encoded = encoded
        self.calls = []

    def __call__(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return self.encoded


@dataclass
class FakeOutput:
    logits: object


class FakeModel:
    def __init__(self, logits):
        self.logits = logits
        self.calls = []
        self.device = None
        self.eval_called = False

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.eval_called = True
        return self

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return FakeOutput(self.logits)


class StaticExtractor:
    def __init__(self, entities):
        self.entities = entities

    def extract(self, text):
        return [dict(entity) for entity in self.entities]


class FailingExtractor:
    def __init__(self, message="checkpoint unavailable"):
        self.message = message

    def extract(self, text):
        raise RuntimeError(self.message)


def test_bio_label_space_has_o_plus_begin_inside_for_all_official_types():
    assert len(BIO_LABELS) == 11
    assert BIO_LABELS[0] == "O"
    for entity_type in OFFICIAL_ENTITY_TYPES:
        assert f"B-{entity_type}" in LABEL_TO_ID
        assert f"I-{entity_type}" in LABEL_TO_ID
    assert {ID_TO_LABEL[index] for index in range(11)} == set(BIO_LABELS)


def test_alignment_covers_all_types_and_preserves_vietnamese_character_offsets():
    surfaces = (
        ("đau đầu", SYMPTOM),
        ("AST", LAB_NAME),
        ("319", LAB_RESULT),
        ("viêm phổi", DIAGNOSIS),
        ("aspirin", MEDICATION),
    )
    text = " | ".join(surface for surface, _ in surfaces)
    entities = [_entity(text, surface, entity_type) for surface, entity_type in surfaces]
    offsets = [(0, 0)]
    for entity in entities:
        start, end = entity["position"]
        cursor = start
        for token in entity["text"].split():
            token_start = text.index(token, cursor, end)
            token_end = token_start + len(token)
            offsets.append((token_start, token_end))
            cursor = token_end
    offsets.append((0, 0))

    label_ids = align_entities_to_bio_labels(offsets, entities)
    labels = [ID_TO_LABEL[label] if label != -100 else "IGN" for label in label_ids]

    assert labels == [
        "IGN",
        f"B-{SYMPTOM}",
        f"I-{SYMPTOM}",
        f"B-{LAB_NAME}",
        f"B-{LAB_RESULT}",
        f"B-{DIAGNOSIS}",
        f"I-{DIAGNOSIS}",
        f"B-{MEDICATION}",
        "IGN",
    ]
    assert text[entities[0]["position"][0] : entities[0]["position"][1]] == "đau đầu"


def test_alignment_keeps_inside_label_when_overflow_window_starts_mid_entity():
    text = "viêm phổi"
    entity = _entity(text, text, DIAGNOSIS)
    offsets = [(5, 10)]

    labels = align_entities_to_bio_labels(offsets, [entity])

    assert labels == [LABEL_TO_ID[f"I-{DIAGNOSIS}"]]


def test_decoder_recovers_malformed_inside_transitions_and_uses_raw_slices():
    text = "đau đầu sốt"
    offsets = [(0, 3), (4, 7), (8, 11)]
    labels = [f"I-{SYMPTOM}", f"I-{SYMPTOM}", f"I-{DIAGNOSIS}"]

    spans = decode_bio_spans(offsets, labels)
    entities = decoded_spans_to_entities(text, spans)

    assert entities == [
        {
            "text": "đau đầu",
            "position": [0, 7],
            "type": SYMPTOM,
            "assertions": [],
            "candidates": [],
        },
        {
            "text": "sốt",
            "position": [8, 11],
            "type": DIAGNOSIS,
            "assertions": [],
            "candidates": [],
        },
    ]
    validate_file_payload(entities, raw_text=text)


def test_sliding_window_span_merge_deduplicates_and_resolves_type_overlap():
    spans = [
        DecodedSpan(10, 17, SYMPTOM, 0.8),
        DecodedSpan(10, 17, SYMPTOM, 0.9),
        DecodedSpan(14, 20, SYMPTOM, 0.7),
        DecodedSpan(10, 20, DIAGNOSIS, 0.85),
        DecodedSpan(30, 37, MEDICATION, 0.6),
    ]

    merged = merge_sliding_window_spans(spans)

    assert merged == [
        DecodedSpan(10, 20, SYMPTOM, 0.9),
        DecodedSpan(30, 37, MEDICATION, 0.6),
    ]


def test_neural_extractor_runs_overlapping_windows_and_returns_one_exact_raw_span():
    text = "Bệnh nhân đau đầu."
    start = text.index("đau")
    middle = start + len("đau")
    end = text.index("đầu") + len("đầu")
    offsets = [
        [(0, 0), (start, middle), (0, 0), (0, 0)],
        [(0, 0), (start, middle), (middle + 1, end), (0, 0)],
    ]
    encoded = {
        "input_ids": [[0, 1, 2, 0], [0, 1, 2, 0]],
        "attention_mask": [[1, 1, 0, 0], [1, 1, 1, 1]],
        "offset_mapping": offsets,
        "overflow_to_sample_mapping": [0, 0],
    }
    tokenizer = FakeTokenizer(encoded)
    model = FakeModel(
        [
            _logits(
                LABEL_TO_ID["O"],
                LABEL_TO_ID[f"B-{SYMPTOM}"],
                LABEL_TO_ID["O"],
                LABEL_TO_ID["O"],
            ),
            _logits(
                LABEL_TO_ID["O"],
                LABEL_TO_ID[f"B-{SYMPTOM}"],
                LABEL_TO_ID[f"I-{SYMPTOM}"],
                LABEL_TO_ID["O"],
            ),
        ]
    )
    extractor = NeuralEntityExtractor(
        config=NeuralNERConfig(
            model_path="unused-local-fixture",
            device="cpu",
            max_length=4,
            stride=1,
            batch_size=2,
        ),
        tokenizer=tokenizer,
        model=model,
    )

    entities = extractor.extract(text)

    assert entities == [_entity(text, "đau đầu", SYMPTOM)]
    _, call_kwargs = tokenizer.calls[0]
    assert call_kwargs["return_offsets_mapping"] is True
    assert call_kwargs["return_overflowing_tokens"] is True
    assert call_kwargs["max_length"] == 4
    assert call_kwargs["stride"] == 1
    assert "offset_mapping" not in model.calls[0]
    assert "overflow_to_sample_mapping" not in model.calls[0]
    assert model.eval_called is True


def test_neural_per_type_thresholds_filter_spans_before_overlap_merge():
    text = "đau aspirin"
    encoded = {
        "input_ids": [[0, 1, 2, 0]],
        "attention_mask": [[1, 1, 1, 1]],
        "offset_mapping": [[(0, 0), (0, 3), (4, 11), (0, 0)]],
        "overflow_to_sample_mapping": [0],
    }
    tokenizer = FakeTokenizer(encoded)
    model = FakeModel(
        [[
            _logits(LABEL_TO_ID["O"])[0],
            _weak_logits(LABEL_TO_ID[f"B-{SYMPTOM}"]),
            _logits(LABEL_TO_ID[f"B-{MEDICATION}"])[0],
            _logits(LABEL_TO_ID["O"])[0],
        ]]
    )
    extractor = NeuralEntityExtractor(
        config=NeuralNERConfig(
            model_path="unused-local-fixture",
            device="cpu",
            confidence_threshold=0.0,
            confidence_thresholds={SYMPTOM: 0.5, MEDICATION: 0.5},
        ),
        tokenizer=tokenizer,
        model=model,
    )

    assert extractor.extract(text) == [_entity(text, "aspirin", MEDICATION)]


@pytest.mark.parametrize(
    ("thresholds", "message"),
    [
        ({"NOT_OFFICIAL": 0.5}, "unsupported entity type"),
        ({SYMPTOM: True}, "must be numeric"),
        ({SYMPTOM: float("nan")}, "must be in"),
        ({SYMPTOM: 1.01}, "must be in"),
    ],
)
def test_neural_per_type_thresholds_are_strictly_validated(thresholds, message):
    with pytest.raises(ValueError, match=message):
        NeuralNERConfig(confidence_thresholds=thresholds)


def test_hybrid_prioritizes_rules_adds_lab_prepass_and_keeps_non_overlapping_neural():
    text = "đau đầu; NEUT%: 76,4; aspirin"
    rule_entities = [_entity(text, "đau đầu", SYMPTOM)]
    neural_entities = [
        _entity(text, "đau đầu", DIAGNOSIS),
        _entity(text, "aspirin", MEDICATION),
    ]
    hybrid = HybridEntityExtractor(
        StaticExtractor(neural_entities),
        StaticExtractor(rule_entities),
    )

    entities = hybrid.extract(text)
    by_text = {entity["text"]: entity for entity in entities}

    assert by_text["đau đầu"]["type"] == SYMPTOM
    assert by_text["NEUT%"]["type"] == LAB_NAME
    assert by_text["76,4"]["type"] == LAB_RESULT
    assert by_text["aspirin"]["type"] == MEDICATION
    assert hybrid.last_fallback_error is None
    validate_file_payload(entities, raw_text=text)


def test_hybrid_falls_back_to_rules_observably_but_strict_mode_propagates():
    text = "Bệnh nhân đau đầu."
    rule_entities = [_entity(text, "đau đầu", SYMPTOM)]
    failing = FailingExtractor()
    fallback_hybrid = HybridEntityExtractor(
        failing,
        StaticExtractor(rule_entities),
        fallback_on_neural_error=True,
    )

    assert fallback_hybrid.extract(text) == rule_entities
    assert isinstance(fallback_hybrid.last_fallback_error, RuntimeError)

    strict_hybrid = HybridEntityExtractor(
        failing,
        StaticExtractor(rule_entities),
        fallback_on_neural_error=False,
    )
    with pytest.raises(RuntimeError, match="checkpoint unavailable"):
        strict_hybrid.extract(text)


def test_explicit_fallback_wrapper_does_not_change_strict_primary_behavior():
    text = "Bệnh nhân đau đầu."
    rule_entities = [_entity(text, "đau đầu", SYMPTOM)]
    strict_neural = FailingExtractor("strict neural failure")

    with pytest.raises(RuntimeError, match="strict neural failure"):
        strict_neural.extract(text)

    wrapped = FallbackEntityExtractor(strict_neural, StaticExtractor(rule_entities))
    assert wrapped.extract(text) == rule_entities
    assert isinstance(wrapped.last_fallback_error, RuntimeError)


def test_invalid_bio_label_is_rejected_instead_of_silently_retyped():
    with pytest.raises(ValueError, match="invalid BIO label"):
        decode_bio_spans([(0, 3)], ["I-NOT_AN_OFFICIAL_TYPE"])


def test_checkpoint_loader_forces_fast_local_only_components(monkeypatch):
    calls = []
    fake_tokenizer = object()
    fake_model = object()

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append(("tokenizer", path, kwargs))
            return fake_tokenizer

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append(("model", path, kwargs))
            return fake_model

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    fake_transformers.AutoModelForTokenClassification = FakeAutoModel
    fake_torch = ModuleType("torch")
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    tokenizer, model, torch_module = load_local_ner_components("local/checkpoint")

    assert tokenizer is fake_tokenizer
    assert model is fake_model
    assert torch_module is fake_torch
    assert calls == [
        (
            "tokenizer",
            "local/checkpoint",
            {
                "use_fast": True,
                "local_files_only": True,
                "fix_mistral_regex": False,
            },
        ),
        ("model", "local/checkpoint", {"local_files_only": True}),
    ]
