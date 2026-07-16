from dataclasses import replace

import pytest

from clinical_nlp.linking.candidate_set import (
    ALIAS_METHOD,
    COMBINED_METHOD,
    DIAGNOSIS,
    MEDICATION,
    CandidateScore,
)
from clinical_nlp.linking.cross_encoder import (
    CROSS_ENCODER_METHOD,
    DEFAULT_CROSS_ENCODER_BASE_MODEL,
    DEFAULT_CROSS_ENCODER_BASE_REVISION,
    DEFAULT_CROSS_ENCODER_MODEL_ID,
    DEFAULT_CROSS_ENCODER_MODEL_PATH,
    CrossEncoderInputError,
    CrossEncoderCandidateLinker,
    CrossEncoderReranker,
    CrossEncoderSelectionConfig,
    CrossEncoderUnavailableError,
    LocalCrossEncoderScorer,
    build_candidate_text,
    build_mention_context,
    build_pair_examples,
)
from clinical_nlp.terminology import (
    ICD10,
    RXNORM,
    Alias,
    TerminologyTerm,
    build_default_terminology_indexes,
    build_terminology_index,
)


class FixtureScorer:
    model_id = "fixture-cross-encoder-v1"

    def __init__(self, scores):
        self.scores = dict(scores)
        self.seen_pairs = ()

    def score(self, pairs):
        self.seen_pairs = tuple(pairs)
        return tuple(self.scores[pair.code] for pair in pairs)


class FailingScorer(FixtureScorer):
    def score(self, pairs):
        raise RuntimeError("fixture CUDA device unavailable")


class FixturePoolLinker:
    method = COMBINED_METHOD

    def __init__(self, candidates, *, fallback_reasons=None):
        self.candidates = tuple(candidates)
        self.calls = []
        self.fallback_reasons = dict(fallback_reasons or {})

    def retrieval_pool(self, entity):
        self.calls.append(dict(entity))
        return self.candidates

    def status_report(self):
        status = "alias_fallback" if self.fallback_reasons else "ready"
        return {
            "requested_method": COMBINED_METHOD,
            "effective_method": (
                ALIAS_METHOD if self.fallback_reasons else COMBINED_METHOD
            ),
            "per_terminology": {
                terminology: {
                    "status": status,
                    "fallback_reason": self.fallback_reasons.get(terminology),
                }
                for terminology in (ICD10, RXNORM)
            },
            "fallback_reasons": dict(self.fallback_reasons),
        }


class FixtureAliasLinker:
    method = ALIAS_METHOD

    def __init__(self):
        self.calls = 0

    def link(self, text, entities):
        self.calls += 1
        linked = []
        for entity in entities:
            updated = dict(entity)
            updated["candidates"] = (
                ["J18"] if entity.get("type") == DIAGNOSIS else []
            )
            linked.append(updated)
        return linked


def _candidate(code, score, terminology=ICD10):
    return CandidateScore(
        code=code,
        score=score,
        terminology=terminology,
        evidence=f"fixture:{code}",
    )


def _entity(raw_text, mention, entity_type=DIAGNOSIS, *, candidates=None):
    start = raw_text.index(mention)
    return {
        "text": mention,
        "position": [start, start + len(mention)],
        "type": entity_type,
        "assertions": ["isHistorical"],
        "candidates": [] if candidates is None else list(candidates),
    }


def test_default_artifact_and_model_identity_are_pinned_to_us015_minilm():
    assert DEFAULT_CROSS_ENCODER_MODEL_PATH.as_posix() == (
        "models/us017-cross-encoder/checkpoint-final"
    )
    assert DEFAULT_CROSS_ENCODER_BASE_MODEL == (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    assert DEFAULT_CROSS_ENCODER_BASE_REVISION == (
        "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
    )
    assert DEFAULT_CROSS_ENCODER_BASE_MODEL in DEFAULT_CROSS_ENCODER_MODEL_ID
    assert DEFAULT_CROSS_ENCODER_BASE_REVISION in DEFAULT_CROSS_ENCODER_MODEL_ID


def test_mention_context_uses_raw_offsets_and_bounded_context():
    raw_text = "012345 viêm phổi abcdef"
    entity = _entity(raw_text, "viêm phổi")

    formatted = build_mention_context(raw_text, entity, context_chars=4)

    assert formatted == (
        "mention: viêm phổi\n"
        "context_before: 345 \n"
        "context_after:  abc"
    )
    assert entity["position"] == [7, 16]
    assert raw_text[slice(*entity["position"])] == entity["text"]


def test_mention_context_rejects_text_that_does_not_match_raw_offsets():
    raw_text = "Chẩn đoán viêm phổi."
    entity = _entity(raw_text, "viêm phổi")
    entity["text"] = "đau đầu"

    with pytest.raises(CrossEncoderInputError, match="raw character offsets"):
        build_mention_context(raw_text, entity)


def test_candidate_text_has_deterministic_terminology_backed_description():
    terminology_index = build_terminology_index(
        [
            TerminologyTerm(
                terminology=ICD10,
                code="X01",
                preferred_name="Example disease",
                synonyms=("Zulu synonym", "Alpha synonym"),
                aliases=(
                    Alias("ví dụ z", "fixture"),
                    Alias("bệnh ví dụ", "fixture"),
                ),
                source="fixture",
                version="1",
            )
        ]
    )

    formatted = build_candidate_text("X01", terminology_index)

    assert formatted == (
        "preferred_name: Example disease\n"
        "synonyms: Alpha synonym | Zulu synonym\n"
        "aliases: bệnh ví dụ | ví dụ z\n"
        "short_description: Example disease (icd10 code X01)"
    )
    assert "fixture" not in formatted


def test_pair_examples_are_code_ordered_and_label_pool_negatives():
    indexes = build_default_terminology_indexes()
    raw_text = "Chẩn đoán viêm phổi đau đầu."
    entity = _entity(raw_text, "viêm phổi đau đầu")
    pool = (
        _candidate("R51", 0.72),
        _candidate("K21.9", 0.64),
        _candidate("J18", 0.86),
    )

    pairs = build_pair_examples(
        raw_text,
        entity,
        pool,
        indexes[ICD10],
        positive_codes=("R51", "J18"),
    )

    assert [pair.code for pair in pairs] == ["J18", "K21.9", "R51"]
    assert [pair.label for pair in pairs] == [1, 0, 1]
    assert [pair.retrieval_score for pair in pairs] == [0.86, 0.64, 0.72]
    assert all(pair.pair_a == pairs[0].pair_a for pair in pairs)
    assert all("short_description:" in pair.pair_b for pair in pairs)
    assert [candidate.code for candidate in pool] == ["R51", "K21.9", "J18"]


def test_pair_examples_reject_cross_terminology_and_duplicate_codes():
    indexes = build_default_terminology_indexes()
    raw_text = "Dùng aspirin."
    entity = _entity(raw_text, "aspirin", MEDICATION)

    with pytest.raises(CrossEncoderInputError, match="crosses terminology"):
        build_pair_examples(
            raw_text,
            entity,
            (_candidate("J18", 1.0),),
            indexes[RXNORM],
        )

    duplicate = _candidate("1191", 1.0, RXNORM)
    with pytest.raises(CrossEncoderInputError, match="duplicate code"):
        build_pair_examples(
            raw_text,
            entity,
            (duplicate, replace(duplicate, score=0.9)),
            indexes[RXNORM],
        )

    with pytest.raises(CrossEncoderInputError, match="positive code.*absent"):
        build_pair_examples(
            raw_text,
            entity,
            (duplicate,),
            indexes[RXNORM],
            positive_codes=("161",),
        )


def test_reranker_orders_score_desc_then_code_and_selects_only_from_pool():
    indexes = build_default_terminology_indexes()
    raw_text = "Chẩn đoán viêm phổi đau đầu."
    entity = _entity(raw_text, "viêm phổi đau đầu")
    pool = (
        _candidate("R51", 0.72),
        _candidate("K21.9", 0.64),
        _candidate("J18", 0.86),
    )
    scorer = FixtureScorer({"J18": 0.8, "K21.9": 0.4, "R51": 0.8})
    configs = {
        ICD10: CrossEncoderSelectionConfig(
            score_threshold=0.5,
            max_candidates=2,
        )
    }
    reranker = CrossEncoderReranker(indexes, scorer, configs=configs)

    ranked = reranker.rank(raw_text, entity, pool)
    selected = reranker.select(raw_text, entity, pool)

    assert [item.code for item in ranked] == ["J18", "R51", "K21.9"]
    assert [candidate.code for candidate in selected] == ["J18", "R51"]
    assert {candidate.code for candidate in selected} <= {
        candidate.code for candidate in pool
    }
    assert all(candidate.evidence.startswith("cross_encoder:") for candidate in selected)


def test_per_terminology_config_and_link_entity_preserve_raw_fields():
    indexes = build_default_terminology_indexes()
    raw_text = "Tiền sử dùng aspirin."
    entity = _entity(raw_text, "aspirin", MEDICATION, candidates=("old",))
    original = {
        key: list(value) if isinstance(value, list) else value
        for key, value in entity.items()
    }
    pool = (
        _candidate("1191", 1.0, RXNORM),
        _candidate("161", 0.4, RXNORM),
    )
    scorer = FixtureScorer({"1191": 0.91, "161": 0.9})
    reranker = CrossEncoderReranker(
        indexes,
        scorer,
        configs={
            RXNORM: CrossEncoderSelectionConfig(
                score_threshold=0.0,
                max_candidates=1,
            )
        },
    )

    linked = reranker.link_entity(raw_text, entity, pool)

    assert linked == {**original, "candidates": ["1191"]}
    assert entity == original
    assert linked["text"] == raw_text[slice(*linked["position"])]
    assert linked["assertions"] == ["isHistorical"]


@pytest.mark.parametrize("scores", [(0.9,), (float("nan"), 0.8), (1.1, 0.8)])
def test_invalid_neural_scores_fail_explicitly_without_fallback(scores):
    indexes = build_default_terminology_indexes()
    raw_text = "Chẩn đoán viêm phổi."
    entity = _entity(raw_text, "viêm phổi")
    pool = (_candidate("J18", 1.0), _candidate("R51", 0.4))

    class InvalidScorer:
        model_id = "invalid-fixture"

        def score(self, pairs):
            return scores

    reranker = CrossEncoderReranker(indexes, InvalidScorer())

    with pytest.raises(CrossEncoderUnavailableError):
        reranker.select(raw_text, entity, pool)


def test_runtime_failure_is_explicit_and_does_not_return_retrieval_order():
    indexes = build_default_terminology_indexes()
    raw_text = "Chẩn đoán viêm phổi."
    entity = _entity(raw_text, "viêm phổi")
    pool = (_candidate("J18", 1.0),)
    reranker = CrossEncoderReranker(indexes, FailingScorer({}))

    with pytest.raises(
        CrossEncoderUnavailableError,
        match="fixture CUDA device unavailable",
    ):
        reranker.select(raw_text, entity, pool)


def test_non_availability_runtime_failure_is_not_hidden_as_fallback():
    indexes = build_default_terminology_indexes()
    raw_text = "Chẩn đoán viêm phổi."
    entity = _entity(raw_text, "viêm phổi")
    pool = (_candidate("J18", 1.0),)

    class BuggyScorer:
        model_id = "buggy-fixture"

        def score(self, pairs):
            del pairs
            raise RuntimeError("unexpected classifier shape")

    reranker = CrossEncoderReranker(indexes, BuggyScorer())

    with pytest.raises(RuntimeError, match="unexpected classifier shape"):
        reranker.select(raw_text, entity, pool)


def test_batch_wrapper_uses_one_fixed_combined_pool_and_preserves_entities():
    indexes = build_default_terminology_indexes()
    raw_text = "Chẩn đoán viêm phổi, còn ho nhẹ."
    diagnosis = _entity(raw_text, "viêm phổi")
    symptom = _entity(raw_text, "ho", "TRIỆU_CHỨNG")
    pool = FixturePoolLinker(
        (_candidate("R51", 0.4), _candidate("J18", 1.0))
    )
    scorer = FixtureScorer({"J18": 0.9, "R51": 0.1})
    reranker = CrossEncoderReranker(
        indexes,
        scorer,
        configs={
            ICD10: CrossEncoderSelectionConfig(
                score_threshold=0.5,
                max_candidates=1,
            )
        },
    )
    alias = FixtureAliasLinker()
    wrapper = CrossEncoderCandidateLinker(pool, reranker, alias)

    linked = wrapper.link(raw_text, (diagnosis, symptom))
    status = wrapper.status_report()

    assert [entity["candidates"] for entity in linked] == [["J18"], []]
    assert len(pool.calls) == 1
    assert alias.calls == 0
    assert linked[0]["position"] == diagnosis["position"]
    assert linked[0]["assertions"] == diagnosis["assertions"]
    assert linked[1]["text"] == symptom["text"]
    assert status["requested_method"] == CROSS_ENCODER_METHOD
    assert status["effective_method"] == CROSS_ENCODER_METHOD
    assert status["pool_method"] == COMBINED_METHOD
    assert status["fallback"] == {"used": False, "reason": None}


def test_batch_wrapper_atomically_falls_back_to_alias_on_runtime_failure():
    indexes = build_default_terminology_indexes()
    raw_text = "Chẩn đoán viêm phổi."
    entity = _entity(raw_text, "viêm phổi", candidates=("old",))
    pool = FixturePoolLinker((_candidate("J18", 1.0),))
    alias = FixtureAliasLinker()
    wrapper = CrossEncoderCandidateLinker(
        pool,
        CrossEncoderReranker(indexes, FailingScorer({})),
        alias,
    )

    linked = wrapper.link(raw_text, (entity,))
    status = wrapper.status_report()

    assert linked[0]["candidates"] == ["J18"]
    assert linked[0]["position"] == entity["position"]
    assert alias.calls == 1
    assert status["effective_method"] == ALIAS_METHOD
    assert status["fallback"]["used"] is True
    assert "fixture CUDA device unavailable" in status["fallback"]["reason"]
    assert set(status["fallback_reasons"]) == {CROSS_ENCODER_METHOD}


def test_batch_wrapper_preflight_falls_back_when_combined_pool_is_unavailable():
    indexes = build_default_terminology_indexes()
    raw_text = "Chẩn đoán viêm phổi."
    entity = _entity(raw_text, "viêm phổi")
    pool = FixturePoolLinker(
        (_candidate("J18", 1.0),),
        fallback_reasons={ICD10: "fixture index missing"},
    )
    alias = FixtureAliasLinker()
    wrapper = CrossEncoderCandidateLinker(
        pool,
        CrossEncoderReranker(indexes, FixtureScorer({"J18": 1.0})),
        alias,
    )

    linked = wrapper.link(raw_text, (entity,))

    assert linked[0]["candidates"] == ["J18"]
    assert pool.calls == []
    assert alias.calls == 1
    assert wrapper.effective_method == ALIAS_METHOD
    assert "combined retrieval unavailable" in wrapper.status_report()["fallback"][
        "reason"
    ]


def test_batch_wrapper_preflight_falls_back_when_checkpoint_is_missing(tmp_path):
    indexes = build_default_terminology_indexes()
    raw_text = "Chẩn đoán viêm phổi."
    entity = _entity(raw_text, "viêm phổi")
    pool = FixturePoolLinker((_candidate("J18", 1.0),))
    alias = FixtureAliasLinker()
    wrapper = CrossEncoderCandidateLinker(
        pool,
        CrossEncoderReranker(
            indexes,
            LocalCrossEncoderScorer(tmp_path / "missing-checkpoint"),
        ),
        alias,
    )

    linked = wrapper.link(raw_text, (entity,))

    assert linked[0]["candidates"] == ["J18"]
    assert pool.calls == []
    assert alias.calls == 1
    assert wrapper.effective_method == ALIAS_METHOD
    assert "checkpoint directory does not exist" in wrapper.status_report()[
        "fallback"
    ]["reason"]


def test_missing_local_checkpoint_raises_explicit_unavailable_error(tmp_path):
    scorer = LocalCrossEncoderScorer(tmp_path / "missing-checkpoint")

    with pytest.raises(
        CrossEncoderUnavailableError,
        match="checkpoint directory does not exist",
    ):
        _ = scorer.parameter_count


def test_runtime_metadata_reports_measured_parameter_count_and_local_only_fields(
    tmp_path,
):
    class Parameter:
        def __init__(self, count):
            self.count = count

        def numel(self):
            return self.count

    class Model:
        def parameters(self):
            return (Parameter(100), Parameter(25))

    scorer = LocalCrossEncoderScorer(tmp_path / "checkpoint", device="cuda")
    scorer._model = Model()

    metadata = scorer.runtime_metadata()

    assert metadata["parameter_count"] == 125
    assert metadata["uses_external_api"] is False
    assert metadata["normal_inference_network_required"] is False
    assert metadata["model_path"] == (tmp_path / "checkpoint").as_posix()
    assert metadata["base_revision"] == DEFAULT_CROSS_ENCODER_BASE_REVISION
