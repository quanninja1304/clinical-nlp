import hashlib
import shutil
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from clinical_nlp.batch import build_default_pipeline
from clinical_nlp.linking import (
    ALIAS_METHOD,
    COMBINED_METHOD,
    EMBEDDING_INDEX_FILENAMES,
    EMBEDDING_METHOD,
    CandidateSetLinker,
    EmbeddingRetrievalError,
    TransformerTextEncoder,
    build_embedding_index,
    build_embedding_indexes,
    load_embedding_index,
    load_embedding_indexes,
)
from clinical_nlp.linking.candidate_set import (
    DEFAULT_TYPE_CONFIGS,
    DIAGNOSIS,
    MEDICATION,
)
from clinical_nlp.terminology import ICD10, RXNORM, IndexedName, TerminologyIndex


class DeterministicEncoder:
    model_id = "fixture-multilingual-encoder-v1"
    compatibility_fingerprint = hashlib.sha256(
        b"fixture-multilingual-encoder-v1:contract-v1"
    ).hexdigest()

    def __init__(self, vectors=None):
        self.vectors = dict(vectors or {})

    def encode(self, texts):
        return np.asarray(
            [self.vectors.get(text, _hashed_vector(text)) for text in texts],
            dtype=np.float32,
        )


class FailingEncoder(DeterministicEncoder):
    def encode(self, texts):
        raise RuntimeError("fixture device unavailable")


class MismatchedEncoder(DeterministicEncoder):
    compatibility_fingerprint = hashlib.sha256(
        b"fixture-multilingual-encoder-v1:different-artifact"
    ).hexdigest()


def test_icd10_embedding_uses_its_calibrated_threshold():
    config = DEFAULT_TYPE_CONFIGS[DIAGNOSIS]

    assert config.threshold == 0.5
    assert config.embedding_threshold == 0.7
    assert config.retrieval_threshold == config.embedding_retrieval_threshold == 0.25


def _hashed_vector(text):
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [float(digest[0] + 1), float(digest[1] + 1), float(digest[2] + 1)]


def _entry(terminology, code, text, *, kind="preferred"):
    return IndexedName(
        terminology=terminology,
        code=code,
        text=text,
        normalized_text=text.casefold(),
        kind=kind,
        provenance="fixture",
    )


def _index(terminology, entries):
    grouped = {}
    for entry in entries:
        grouped.setdefault(entry.normalized_text, []).append(entry)
    return TerminologyIndex(
        terminology=terminology,
        terms_by_code={},
        entries_by_normalized_text={
            key: tuple(value) for key, value in reversed(tuple(grouped.items()))
        },
    )


def _two_terminology_indexes():
    return {
        ICD10: _index(
            ICD10,
            [
                _entry(ICD10, "B02", "Beta disease"),
                _entry(ICD10, "A01", "Alpha disease"),
            ],
        ),
        RXNORM: _index(
            RXNORM,
            [
                _entry(RXNORM, "200", "Beta medicine"),
                _entry(RXNORM, "100", "Alpha medicine"),
            ],
        ),
    }


def _ready_two_terminology_linker(method=EMBEDDING_METHOD):
    terminology_indexes = _two_terminology_indexes()
    encoder = DeterministicEncoder()
    embedding_indexes = {
        terminology: build_embedding_index(index, encoder)
        for terminology, index in terminology_indexes.items()
    }
    return CandidateSetLinker(
        indexes=terminology_indexes,
        method=method,
        embedding_indexes=embedding_indexes,
        embedding_encoder=encoder,
    )


def test_build_writes_separate_deterministic_icd10_and_rxnorm_indexes(tmp_path):
    encoder = DeterministicEncoder()
    terminology_indexes = _two_terminology_indexes()
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    first = build_embedding_indexes(terminology_indexes, encoder, first_dir)
    build_embedding_indexes(dict(reversed(tuple(terminology_indexes.items()))), encoder, second_dir)

    assert set(first) == {ICD10, RXNORM}
    for terminology, filename in EMBEDDING_INDEX_FILENAMES.items():
        first_path = first_dir / filename
        second_path = second_dir / filename
        assert first_path.is_file()
        assert first_path.read_bytes() == second_path.read_bytes()
        assert first[terminology].terminology == terminology

    loaded = load_embedding_indexes(first_dir)
    assert loaded[ICD10].terminology == ICD10
    assert loaded[RXNORM].terminology == RXNORM
    assert loaded[ICD10].source_fingerprint != loaded[RXNORM].source_fingerprint


def test_query_deduplicates_codes_and_orders_score_desc_then_code_asc(tmp_path):
    terminology_index = _index(
        ICD10,
        [
            _entry(ICD10, "B", "Beta"),
            _entry(ICD10, "A", "Alpha synonym", kind="synonym"),
            _entry(ICD10, "A", "Alpha"),
        ],
    )
    encoder = DeterministicEncoder(
        {
            "Alpha": [1.0, 0.0],
            "Alpha synonym": [0.5, 0.5],
            "Beta": [1.0, 0.0],
            "query": [1.0, 0.0],
        }
    )
    path = tmp_path / "icd10.npz"
    build_embedding_index(terminology_index, encoder, path)

    loaded = load_embedding_index(path, expected_terminology=ICD10)
    hits = loaded.query("query", encoder, top_k=None, min_score=0.0)

    assert [hit.code for hit in hits] == ["A", "B"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(1.0)
    assert hits[0].text == "Alpha"


def test_loader_rejects_cross_terminology_artifact(tmp_path):
    source = tmp_path / "source.npz"
    build_embedding_index(
        _index(ICD10, [_entry(ICD10, "A", "Alpha")]),
        DeterministicEncoder(),
        source,
    )
    index_dir = tmp_path / "indexes"
    index_dir.mkdir()
    shutil.copyfile(source, index_dir / EMBEDDING_INDEX_FILENAMES[ICD10])
    shutil.copyfile(source, index_dir / EMBEDDING_INDEX_FILENAMES[RXNORM])

    with pytest.raises(EmbeddingRetrievalError, match="expected 'rxnorm'"):
        load_embedding_indexes(index_dir)


def test_query_rejects_same_model_id_with_different_encoder_artifact():
    terminology_index = _index(ICD10, [_entry(ICD10, "A", "Alpha")])
    index = build_embedding_index(terminology_index, DeterministicEncoder())

    with pytest.raises(
        EmbeddingRetrievalError,
        match="compatibility fingerprint does not match",
    ):
        index.query("Alpha", MismatchedEncoder())


def test_loader_rejects_index_stale_against_live_terminology(tmp_path):
    original = _index(ICD10, [_entry(ICD10, "A", "Alpha")])
    changed = _index(ICD10, [_entry(ICD10, "A", "Alpha changed")])
    path = tmp_path / EMBEDDING_INDEX_FILENAMES[ICD10]
    build_embedding_index(original, DeterministicEncoder(), path)

    with pytest.raises(EmbeddingRetrievalError, match="stale relative to the live"):
        load_embedding_index(
            path,
            expected_terminology=ICD10,
            terminology_index=changed,
        )


def test_candidate_linker_supports_alias_embedding_and_combined_methods():
    terminology_index = _index(
        ICD10,
        [
            _entry(ICD10, "A", "Alpha"),
            _entry(ICD10, "B", "query condition"),
        ],
    )
    encoder = DeterministicEncoder(
        {
            "Alpha": [1.0, 0.0],
            "query condition": [0.0, 1.0],
            "query phrase": [1.0, 0.0],
        }
    )
    embedding_index = build_embedding_index(terminology_index, encoder)
    configs = dict(DEFAULT_TYPE_CONFIGS)
    configs[DIAGNOSIS] = replace(
        configs[DIAGNOSIS],
        threshold=0.2,
        retrieval_threshold=0.0,
        embedding_threshold=0.2,
        embedding_retrieval_threshold=0.0,
        max_candidates=2,
    )
    common = {
        "indexes": {ICD10: terminology_index},
        "configs": configs,
        "embedding_indexes": {ICD10: embedding_index},
        "embedding_encoder": encoder,
    }
    entity = {"type": DIAGNOSIS, "text": "query phrase"}

    alias = CandidateSetLinker(method=ALIAS_METHOD, **common).final_candidates(entity)
    embedding = CandidateSetLinker(method=EMBEDDING_METHOD, **common).final_candidates(entity)
    combined = CandidateSetLinker(method=COMBINED_METHOD, **common).final_candidates(entity)

    assert [candidate.code for candidate in alias] == ["B"]
    assert [candidate.code for candidate in embedding] == ["A"]
    assert [candidate.code for candidate in combined] == ["A", "B"]
    assert [candidate.score for candidate in combined] == pytest.approx([1.0, 0.25])


def test_embedding_linking_preserves_raw_text_offsets_and_assertions():
    linker = _ready_two_terminology_linker()
    text = "Prefix Alpha disease suffix."
    start = text.index("Alpha disease")
    entity = {
        "text": text[start : start + len("Alpha disease")],
        "position": [start, start + len("Alpha disease")],
        "type": DIAGNOSIS,
        "assertions": ["isHistorical"],
        "candidates": [],
    }

    linked = linker.link(text, [entity])

    assert linked[0]["text"] == entity["text"]
    assert linked[0]["position"] == entity["position"]
    assert linked[0]["type"] == entity["type"]
    assert linked[0]["assertions"] == entity["assertions"]
    assert "A01" in linked[0]["candidates"]
    assert entity["position"] == [start, start + len("Alpha disease")]
    assert entity["candidates"] == []


def test_embedding_method_gracefully_falls_back_when_artifacts_are_absent():
    terminology_index = _index(ICD10, [_entry(ICD10, "B", "query condition")])
    configs = dict(DEFAULT_TYPE_CONFIGS)
    configs[DIAGNOSIS] = replace(configs[DIAGNOSIS], threshold=0.2)
    linker = CandidateSetLinker(
        indexes={ICD10: terminology_index},
        configs=configs,
        method=EMBEDDING_METHOD,
    )

    candidates = linker.final_candidates({"type": DIAGNOSIS, "text": "query phrase"})

    assert [candidate.code for candidate in candidates] == ["B"]
    assert linker.fallback_reasons[ICD10] == "embedding encoder is not configured"


def test_preflight_reports_missing_artifacts_without_a_linkable_entity():
    linker = CandidateSetLinker(method=COMBINED_METHOD)

    linked = linker.link("No linkable candidate entity.", [])
    report = linker.status_report()

    assert linked == []
    assert report["requested_method"] == COMBINED_METHOD
    assert report["effective_method"] == ALIAS_METHOD
    assert report["per_terminology"] == {
        ICD10: {
            "status": "alias_fallback",
            "fallback_reason": "embedding encoder is not configured",
        },
        RXNORM: {
            "status": "alias_fallback",
            "fallback_reason": "embedding encoder is not configured",
        },
    }


def test_ready_artifacts_remain_not_exercised_when_no_linkable_entity_exists():
    linker = _ready_two_terminology_linker()

    linker.link("No linkable candidate entity.", [])
    report = linker.status_report()

    assert report["effective_method"] == "not_exercised"
    assert {
        terminology: details["status"]
        for terminology, details in report["per_terminology"].items()
    } == {ICD10: "not_exercised", RXNORM: "not_exercised"}


def test_effective_method_ignores_unexercised_terminology_when_one_is_ready():
    linker = _ready_two_terminology_linker()

    linker.final_candidates({"type": DIAGNOSIS, "text": "Alpha disease"})
    diagnosis_only = linker.status_report()

    assert diagnosis_only["effective_method"] == EMBEDDING_METHOD
    assert diagnosis_only["per_terminology"][ICD10]["status"] == "ready"
    assert diagnosis_only["per_terminology"][RXNORM]["status"] == "not_exercised"

    linker.final_candidates({"type": MEDICATION, "text": "Alpha medicine"})
    both = linker.status_report()

    assert both["effective_method"] == EMBEDDING_METHOD
    assert both["per_terminology"][ICD10]["status"] == "ready"
    assert both["per_terminology"][RXNORM]["status"] == "ready"


def test_effective_method_reports_ready_and_fallback_as_mixed():
    terminology_indexes = _two_terminology_indexes()
    encoder = DeterministicEncoder()
    linker = CandidateSetLinker(
        indexes=terminology_indexes,
        method=COMBINED_METHOD,
        embedding_indexes={
            ICD10: build_embedding_index(terminology_indexes[ICD10], encoder)
        },
        embedding_encoder=encoder,
    )

    preflight = linker.status_report()

    assert preflight["effective_method"] == ALIAS_METHOD
    assert preflight["per_terminology"][ICD10]["status"] == "not_exercised"
    assert preflight["per_terminology"][RXNORM]["status"] == "alias_fallback"

    linker.final_candidates({"type": DIAGNOSIS, "text": "Alpha disease"})
    report = linker.status_report()

    assert report["effective_method"] == "mixed"
    assert report["per_terminology"][ICD10]["status"] == "ready"
    assert report["per_terminology"][RXNORM] == {
        "status": "alias_fallback",
        "fallback_reason": "embedding index is not configured",
    }


def test_embedding_query_failure_gracefully_falls_back_to_alias():
    terminology_index = _index(ICD10, [_entry(ICD10, "B", "query condition")])
    build_encoder = DeterministicEncoder()
    embedding_index = build_embedding_index(terminology_index, build_encoder)
    configs = dict(DEFAULT_TYPE_CONFIGS)
    configs[DIAGNOSIS] = replace(configs[DIAGNOSIS], threshold=0.2)
    linker = CandidateSetLinker(
        indexes={ICD10: terminology_index},
        configs=configs,
        method=EMBEDDING_METHOD,
        embedding_indexes={ICD10: embedding_index},
        embedding_encoder=FailingEncoder(),
    )

    candidates = linker.final_candidates({"type": DIAGNOSIS, "text": "query phrase"})

    assert [candidate.code for candidate in candidates] == ["B"]
    assert "fixture device unavailable" in linker.fallback_reasons[ICD10]
    assert linker.status_report()["per_terminology"][ICD10]["status"] == (
        "alias_fallback"
    )


def test_embedding_query_does_not_swallow_arbitrary_programming_runtime_errors():
    class BuggyEncoder(DeterministicEncoder):
        def encode(self, texts):
            raise RuntimeError("programming bug")

    terminology_index = _index(ICD10, [_entry(ICD10, "B", "query condition")])
    embedding_index = build_embedding_index(
        terminology_index,
        DeterministicEncoder(),
    )
    linker = CandidateSetLinker(
        indexes={ICD10: terminology_index},
        method=EMBEDDING_METHOD,
        embedding_indexes={ICD10: embedding_index},
        embedding_encoder=BuggyEncoder(),
    )

    with pytest.raises(RuntimeError, match="programming bug"):
        linker.final_candidates({"type": DIAGNOSIS, "text": "query phrase"})

    assert linker.status_report()["per_terminology"][ICD10]["status"] == (
        "not_exercised"
    )


def test_encoder_fingerprint_mismatch_falls_back_observably():
    terminology_index = _index(ICD10, [_entry(ICD10, "A", "Alpha")])
    embedding_index = build_embedding_index(
        terminology_index,
        DeterministicEncoder(),
    )
    linker = CandidateSetLinker(
        indexes={ICD10: terminology_index},
        method=EMBEDDING_METHOD,
        embedding_indexes={ICD10: embedding_index},
        embedding_encoder=MismatchedEncoder(),
    )

    candidates = linker.final_candidates({"type": DIAGNOSIS, "text": "Alpha"})

    assert [candidate.code for candidate in candidates] == ["A"]
    assert "compatibility fingerprint does not match" in linker.fallback_reasons[ICD10]


def test_stale_supplied_index_falls_back_observably():
    original = _index(ICD10, [_entry(ICD10, "A", "Alpha")])
    live = _index(ICD10, [_entry(ICD10, "A", "Alpha changed")])
    embedding_index = build_embedding_index(original, DeterministicEncoder())
    linker = CandidateSetLinker(
        indexes={ICD10: live},
        method=EMBEDDING_METHOD,
        embedding_indexes={ICD10: embedding_index},
        embedding_encoder=DeterministicEncoder(),
    )

    candidates = linker.final_candidates(
        {"type": DIAGNOSIS, "text": "Alpha changed"}
    )

    assert [candidate.code for candidate in candidates] == ["A"]
    assert "stale relative to the live" in linker.fallback_reasons[ICD10]


def test_batch_pipeline_combined_mode_falls_back_without_local_artifacts(tmp_path):
    pipeline = build_default_pipeline(
        candidate_method=COMBINED_METHOD,
        embedding_model_path=tmp_path / "missing-model",
        embedding_index_dir=tmp_path / "missing-indexes",
    )

    payload = pipeline.predict("Ch\u1ea9n \u0111o\u00e1n vi\u00eam ph\u1ed5i.")

    diagnosis = next(entity for entity in payload if entity["type"] == DIAGNOSIS)
    assert diagnosis["candidates"] == ["J18"]
    assert pipeline.linker.fallback_reasons[ICD10] == (
        "embedding index is not configured"
    )


def test_transformer_fingerprint_covers_artifacts_and_max_length(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    tokenizer_path = model_dir / "tokenizer.json"
    tokenizer_path.write_text('{"version": 1}', encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"fixture-safe-weights")

    short = TransformerTextEncoder(model_dir, model_id="fixture", max_length=64)
    long = TransformerTextEncoder(model_dir, model_id="fixture", max_length=128)
    original_fingerprint = short.compatibility_fingerprint

    assert original_fingerprint != long.compatibility_fingerprint
    tokenizer_path.write_text('{"version": 2}', encoding="utf-8")
    changed = TransformerTextEncoder(model_dir, model_id="fixture", max_length=64)
    assert original_fingerprint != changed.compatibility_fingerprint


def test_registered_transformer_rejects_unpinned_weight_content(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"not-the-pinned-model")
    encoder = TransformerTextEncoder(model_dir)

    with pytest.raises(EmbeddingRetrievalError, match="registered pinned"):
        _ = encoder.compatibility_fingerprint


def test_transformer_backend_loads_only_from_local_files(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"fixture-safe-weights")
    calls = []

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            calls.append(("tokenize", kwargs))
            return {
                "input_ids": torch.ones((len(texts), 2), dtype=torch.long),
                "attention_mask": torch.ones((len(texts), 2), dtype=torch.long),
            }

    class Model:
        def __init__(self):
            self.weight = torch.nn.Parameter(torch.ones(2))

        def to(self, device):
            calls.append(("device", device))
            return self

        def eval(self):
            calls.append(("eval", None))

        def parameters(self):
            return (self.weight,)

        def __call__(self, **encoded):
            rows, tokens = encoded["input_ids"].shape
            hidden = torch.tensor([1.0, 2.0]).repeat(rows, tokens, 1)
            return SimpleNamespace(last_hidden_state=hidden)

    def load_tokenizer(path, **kwargs):
        calls.append(("tokenizer", path, kwargs))
        return Tokenizer()

    def load_model(path, **kwargs):
        calls.append(("model", path, kwargs))
        return Model()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", load_model)
    encoder = TransformerTextEncoder(model_dir, model_id="fixture", batch_size=2)

    vectors = encoder.encode(["alpha", "beta"])
    metadata = encoder.runtime_metadata()

    loaders = [call for call in calls if call[0] in {"tokenizer", "model"}]
    assert all(call[2] == {"local_files_only": True} for call in loaders)
    assert vectors.shape == (2, 2)
    assert np.linalg.norm(vectors, axis=1) == pytest.approx([1.0, 1.0])
    assert metadata["parameter_count"] == 2
    assert metadata["uses_external_api"] is False
