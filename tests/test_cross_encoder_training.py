import json

import pytest

from clinical_nlp.linking.candidate_set import (
    COMBINED_METHOD,
    DIAGNOSIS,
    CandidateScore,
)
from clinical_nlp.terminology import ICD10, build_default_terminology_indexes
from clinical_nlp.training.reranker import (
    DESCRIPTION_POLICY,
    RerankerTrainingDataError,
    build_pairwise_examples,
    load_reranker_records,
    load_reranker_training_config,
    pairwise_data_summary,
)


class FixturePoolLinker:
    method = COMBINED_METHOD
    fallback_reasons = {}

    def __init__(self, codes):
        self.codes = tuple(codes)

    def retrieval_pool(self, entity):
        del entity
        return tuple(
            CandidateScore(
                code=code,
                score=1.0 - index * 0.1,
                terminology=ICD10,
                evidence=f"fixture:{code}",
            )
            for index, code in enumerate(self.codes)
        )


def _record(record_id="r1"):
    text = "Chẩn đoán viêm phổi đau đầu."
    mention = "viêm phổi đau đầu"
    start = text.index(mention)
    return {
        "id": record_id,
        "split": "seed",
        "text": text,
        "entities": [
            {
                "text": mention,
                "position": [start, start + len(mention)],
                "type": DIAGNOSIS,
                "assertions": [],
                "candidates": ["J18", "R51"],
            }
        ],
    }


def test_committed_training_config_excludes_dev_from_optimizer():
    config = load_reranker_training_config()

    assert config.train_splits == ("seed", "silver")
    assert config.eval_split == "dev"
    assert config.eval_split not in config.train_splits
    assert config.retrieval_method == COMBINED_METHOD
    assert config.local_files_only is True
    assert config.candidate_description_policy == DESCRIPTION_POLICY


def test_config_rejects_official_test_usage(tmp_path):
    raw = json.loads(
        open(
            "data/training/configs/cross_encoder_training.json",
            encoding="utf-8",
        ).read()
    )
    raw["official_test_usage"] = "audit"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(RerankerTrainingDataError, match="must be forbidden"):
        load_reranker_training_config(path)


def test_pair_builder_emits_all_positives_and_bounded_same_pool_negatives():
    indexes = build_default_terminology_indexes()
    linker = FixturePoolLinker(("J18", "E11", "R51", "K21.0", "K21.9"))

    examples = build_pairwise_examples(
        [_record()],
        indexes,
        linker,
        max_hard_negatives_per_entity=2,
    )
    summary = pairwise_data_summary(examples)

    assert summary["pairs"] == 4
    assert summary["positive"] == 2
    assert summary["negative"] == 2
    assert summary["per_terminology"][ICD10] == {
        "positive": 2,
        "negative": 2,
        "pairs": 4,
    }
    assert {example.pair.code for example in examples} <= set(linker.codes)
    assert all(example.pair.terminology == ICD10 for example in examples)
    assert all("short_description:" in example.pair.pair_b for example in examples)


def test_pair_builder_is_deterministic_under_record_reversal():
    indexes = build_default_terminology_indexes()
    linker = FixturePoolLinker(("J18", "E11", "R51", "K21.0"))
    records = [_record("b"), _record("a")]

    first = build_pairwise_examples(records, indexes, linker)
    second = build_pairwise_examples(list(reversed(records)), indexes, linker)

    assert first == second
    assert [example.record_id for example in first] == sorted(
        example.record_id for example in first
    )
    assert len({example.example_id for example in first}) == len(first)


def test_pair_builder_fails_instead_of_injecting_missing_gold_code():
    indexes = build_default_terminology_indexes()
    linker = FixturePoolLinker(("J18", "E11"))

    with pytest.raises(RuntimeError, match="absent from the retrieved candidate pool"):
        build_pairwise_examples([_record()], indexes, linker)


def test_reranker_record_loader_forbids_audit_split():
    with pytest.raises(RerankerTrainingDataError, match="seed, silver, or dev"):
        load_reranker_records("data/training", splits=("audit",))
