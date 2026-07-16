import pytest

from clinical_nlp.training import (
    BIO_LABELS,
    IGNORE_LABEL_ID,
    LABEL_TO_ID,
    NerTrainingDataError,
    align_char_spans_to_bio,
    entity_type_distribution,
    load_ner_records,
    load_ner_training_config,
    require_all_entity_types,
    validate_ner_training_readiness,
)
from clinical_nlp.validation.official_schema import OFFICIAL_ENTITY_TYPES


def _entity(text, value, entity_type):
    start = text.index(value)
    return {
        "text": value,
        "position": [start, start + len(value)],
        "type": entity_type,
        "assertions": [],
        "candidates": [],
    }


def test_bio_vocabulary_is_stable_for_all_five_official_types():
    assert len(BIO_LABELS) == 11
    assert BIO_LABELS[0] == "O"
    assert LABEL_TO_ID["O"] == 0
    for entity_type in OFFICIAL_ENTITY_TYPES:
        assert f"B-{entity_type}" in LABEL_TO_ID
        assert f"I-{entity_type}" in LABEL_TO_ID


def test_raw_character_spans_align_across_unicode_subwords_and_punctuation():
    text = "Bệnh nhân đau đầu; HGB: 13,8."
    entities = [
        _entity(text, "đau đầu", OFFICIAL_ENTITY_TYPES[0]),
        _entity(text, "HGB", OFFICIAL_ENTITY_TYPES[1]),
        _entity(text, "13,8", OFFICIAL_ENTITY_TYPES[2]),
    ]
    offsets = [
        (0, 0),
        (0, 4),
        (5, 9),
        (10, 13),
        (14, 17),
        (17, 18),
        (19, 20),
        (20, 22),
        (22, 23),
        (24, 26),
        (26, 27),
        (27, 28),
        (28, 29),
        (0, 0),
    ]
    labels = align_char_spans_to_bio(
        offsets,
        entities,
        special_tokens_mask=[1] + [0] * 12 + [1],
    )

    assert labels[0] == labels[-1] == IGNORE_LABEL_ID
    assert labels[3:5] == [
        LABEL_TO_ID[f"B-{OFFICIAL_ENTITY_TYPES[0]}"],
        LABEL_TO_ID[f"I-{OFFICIAL_ENTITY_TYPES[0]}"],
    ]
    assert labels[6:8] == [
        LABEL_TO_ID[f"B-{OFFICIAL_ENTITY_TYPES[1]}"],
        LABEL_TO_ID[f"I-{OFFICIAL_ENTITY_TYPES[1]}"],
    ]
    assert labels[9:12] == [
        LABEL_TO_ID[f"B-{OFFICIAL_ENTITY_TYPES[2]}"],
        LABEL_TO_ID[f"I-{OFFICIAL_ENTITY_TYPES[2]}"],
        LABEL_TO_ID[f"I-{OFFICIAL_ENTITY_TYPES[2]}"],
    ]


def test_alignment_fails_when_raw_boundary_is_inside_an_unsplittable_token():
    entity = {
        "text": "BC",
        "position": [1, 3],
        "type": OFFICIAL_ENTITY_TYPES[0],
        "assertions": [],
        "candidates": [],
    }

    with pytest.raises(NerTrainingDataError, match="not representable"):
        align_char_spans_to_bio([(0, 0), (0, 3), (0, 0)], [entity])


def test_alignment_rejects_overlapping_training_spans():
    entities = [
        {
            "position": [0, 4],
            "type": OFFICIAL_ENTITY_TYPES[0],
        },
        {
            "position": [3, 7],
            "type": OFFICIAL_ENTITY_TYPES[3],
        },
    ]

    with pytest.raises(NerTrainingDataError, match="overlapping"):
        align_char_spans_to_bio([(0, 4), (4, 7)], entities)


def test_committed_seed_silver_slice_is_ready_for_five_type_training():
    config = load_ner_training_config()
    records = load_ner_records(config.data_root, splits=config.train_splits)

    assert entity_type_distribution(records) == {
        OFFICIAL_ENTITY_TYPES[0]: 6,
        OFFICIAL_ENTITY_TYPES[1]: 4,
        OFFICIAL_ENTITY_TYPES[2]: 4,
        OFFICIAL_ENTITY_TYPES[3]: 3,
        OFFICIAL_ENTITY_TYPES[4]: 4,
    }
    readiness = validate_ner_training_readiness(config)
    assert readiness["passed"] is True
    assert readiness["train_splits"] == ["seed", "silver"]
    assert readiness["train_record_count"] == 7
    assert readiness["leakage_guard"]["passed"] is True


def test_training_coverage_fails_before_model_loading_when_a_type_is_missing():
    records = [
        {
            "entities": [
                {
                    "type": entity_type,
                }
                for entity_type in OFFICIAL_ENTITY_TYPES[:-1]
            ]
        }
    ]

    with pytest.raises(NerTrainingDataError, match="missing official entity type"):
        require_all_entity_types(records)
