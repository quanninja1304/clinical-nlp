import copy
import json
import unicodedata
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.verify import eval_stress_pipeline
from clinical_nlp.evaluation import stress_assertions as assertion_stress
from clinical_nlp.evaluation import stress_pipeline
from clinical_nlp.evaluation import stress_runtime
from clinical_nlp.evaluation.stress_candidates import (
    evaluate_candidate_stress,
    fixed_pool_fingerprint,
    materialize_fixed_combined_pools,
)
from clinical_nlp.evaluation.stress_dataset import (
    REQUIRED_COVERAGE_TAGS,
    StressDatasetError,
    build_stress_dataset,
    load_stress_records,
    stress_dataset_fingerprint,
    stress_distribution_report,
    validate_stress_dataset,
)
from clinical_nlp.evaluation.stress_extraction import evaluate_extraction_stress
from clinical_nlp.linking.candidate_set import (
    COMBINED_METHOD,
    EMBEDDING_METHOD,
    CandidateScore,
    DIAGNOSIS,
    MEDICATION,
)
from clinical_nlp.linking.cross_encoder import CrossEncoderReranker
from clinical_nlp.llm import GenerationResult, LLMFixedPoolReranker
from clinical_nlp.terminology import (
    ICD10,
    RXNORM,
    build_default_terminology_indexes,
)
from clinical_nlp.validation.official_schema import (
    ASSERTION_LABELS,
    OFFICIAL_ENTITY_TYPES,
)


@pytest.fixture(scope="module")
def built_stress_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("stress-evaluation") / "private_like"
    report = build_stress_dataset(root)
    return root, report


@pytest.fixture
def assertion_records():
    text = "Chẩn đoán phân biệt viêm phổi. Không sốt."
    diagnosis_start = text.index("viêm phổi")
    symptom_start = text.index("sốt")
    return [
        {
            "id": "assertion-stress-1",
            "text": text,
            "stress_tags": ["ambiguous_scope"],
            "entities": [
                {
                    "text": "viêm phổi",
                    "position": [
                        diagnosis_start,
                        diagnosis_start + len("viêm phổi"),
                    ],
                    "type": "CHẨN_ĐOÁN",
                    "assertions": [],
                    "candidates": ["J18"],
                },
                {
                    "text": "sốt",
                    "position": [symptom_start, symptom_start + len("sốt")],
                    "type": "TRIỆU_CHỨNG",
                    "assertions": ["isNegated"],
                    "candidates": [],
                },
            ],
        }
    ]


@pytest.fixture
def candidate_records():
    text = "Chẩn đoán viêm phổi. Dùng aspirin."

    def entity(mention, entity_type, candidates):
        start = text.index(mention)
        return {
            "text": mention,
            "position": [start, start + len(mention)],
            "type": entity_type,
            "assertions": [],
            "candidates": candidates,
        }

    gold = [
        entity("viêm phổi", DIAGNOSIS, ["J18"]),
        entity("aspirin", MEDICATION, ["1191"]),
    ]
    base = [{**row, "candidates": []} for row in gold]
    return (
        [{"id": "candidate-stress-1", "text": text, "entities": gold}],
        {"candidate-stress-1": base},
        build_default_terminology_indexes(),
    )


class _PromptAwareGenerator:
    model_name = "fixture-local-llm"

    def __init__(self, *, invalid=False):
        self.invalid = invalid
        self.requests = []

    def generate(self, system_prompt, user_prompt, *, max_new_tokens=None):
        del system_prompt, max_new_tokens
        request = json.loads(user_prompt)
        self.requests.append(request)
        if self.invalid:
            response = {}
        else:
            response = {
                entity["id"]: {
                    "isNegated": entity["text"] == "sốt",
                    "isFamily": False,
                    "isHistorical": False,
                }
                for entity in request["entities"]
            }
        return GenerationResult(
            text=json.dumps(response),
            input_tokens=32,
            generated_tokens=8,
            latency_seconds=0.005,
            peak_vram_bytes=2048,
            model_name=self.model_name,
        )


class _StaticCandidateLinker:
    embedding_encoder = None

    def __init__(self, method):
        self.method = method
        self.effective_method = method
        self.fallback_reasons = {}

    def retrieval_pool(self, entity):
        if entity["type"] == DIAGNOSIS:
            return (
                CandidateScore("J18", 0.95, ICD10, "fixture:gold"),
                CandidateScore("R51", 0.50, ICD10, "fixture:distractor"),
            )
        if entity["type"] == MEDICATION:
            return (
                CandidateScore("1191", 0.95, RXNORM, "fixture:gold"),
                CandidateScore("161", 0.50, RXNORM, "fixture:distractor"),
            )
        return ()

    def link(self, raw_text, entities):
        del raw_text
        return [
            {
                **entity,
                "candidates": [
                    candidate.code
                    for candidate in self.retrieval_pool(entity)[:1]
                ],
            }
            for entity in entities
        ]


class _FixturePairScorer:
    model_id = "fixture-cross-encoder"

    def score(self, pairs):
        return tuple(
            0.99 if pair.code in {"J18", "1191"} else 0.01
            for pair in pairs
        )


class _CandidateRerankGenerator:
    model_name = "fixture-local-candidate-llm"

    def __init__(self, *, invalid=False):
        self.invalid = invalid
        self.load_calls = 0
        self.requests = []

    def load(self):
        self.load_calls += 1

    def generate(self, system_prompt, user_prompt, *, max_new_tokens=None):
        del system_prompt, max_new_tokens
        request = json.loads(user_prompt)
        self.requests.append(request)
        if self.invalid:
            text = "not strict JSON"
        else:
            text = json.dumps(
                {
                    entity_id: {
                        "ranking": list(row["candidates"]),
                        "selected": [next(iter(row["candidates"]))],
                    }
                    for entity_id, row in request["entities"].items()
                }
            )
        return GenerationResult(
            text=text,
            input_tokens=64,
            generated_tokens=16,
            latency_seconds=0.01,
            peak_vram_bytes=4096,
            model_name=self.model_name,
        )


def test_stress_dataset_build_load_check_fingerprint_and_distribution(
    built_stress_root,
):
    root, built = built_stress_root
    checked = build_stress_dataset(root, check=True)
    records = load_stress_records(root)
    fingerprint = stress_dataset_fingerprint(root)
    distribution = stress_distribution_report(records)

    assert built["status"] == "built"
    assert checked["status"] == "verified"
    assert len(records) == 10
    assert [record["id"] for record in records] == sorted(
        record["id"] for record in records
    )
    assert fingerprint == built["fingerprint_sha256"]
    assert fingerprint == checked["fingerprint_sha256"]
    assert distribution == built["distribution"]
    assert distribution == json.loads((root / "distribution.json").read_text())
    assert all(
        distribution["entities_per_type"][name] > 0
        for name in OFFICIAL_ENTITY_TYPES
    )
    assert all(
        distribution["coverage_tags"][tag] > 0
        for tag in REQUIRED_COVERAGE_TAGS
    )
    assert distribution["robustness_cases"] == {
        "crlf_documents": 1,
        "unicode_combining_documents": 1,
        "unicode_variation_selector_documents": 1,
    }


def test_stress_dataset_preserves_exact_crlf_and_unicode_offsets(
    built_stress_root,
):
    root, _ = built_stress_root
    records = load_stress_records(root)
    for record in records:
        for entity in record["entities"]:
            start, end = entity["position"]
            assert record["text"][start:end] == entity["text"]

    crlf_record = next(record for record in records if "crlf" in record["features"])
    assert b"\r\n" in Path(crlf_record["input_path"]).read_bytes()
    assert "\r\n" in crlf_record["text"]
    entity_after_crlf = next(
        entity
        for entity in crlf_record["entities"]
        if entity["position"][0] > crlf_record["text"].index("\r\n")
    )
    raw_start = entity_after_crlf["position"][0]
    normalized_text = crlf_record["text"].replace("\r\n", "\n")
    assert raw_start == crlf_record["text"].index(entity_after_crlf["text"])
    assert normalized_text.index(entity_after_crlf["text"]) < raw_start

    unicode_record = next(
        record
        for record in records
        if "unicode_combining" in record["features"]
    )
    assert "\ufe0f" in unicode_record["text"]
    decomposed_entity = next(
        entity
        for entity in unicode_record["entities"]
        if any(unicodedata.combining(char) for char in entity["text"])
    )
    start, end = decomposed_entity["position"]
    assert not unicodedata.is_normalized("NFC", decomposed_entity["text"])
    assert unicode_record["text"][start:end] == decomposed_entity["text"]
    assert start == unicode_record["text"].index(decomposed_entity["text"])
    assert len(unicode_record["text"][:start].encode("utf-8")) != start


def test_stress_dataset_annotation_order_and_drift_rejection(tmp_path):
    root = tmp_path / "ordered"
    build_stress_dataset(root)
    records = load_stress_records(root)

    for record in records:
        for entity in record["entities"]:
            assertions = entity["assertions"]
            assert assertions == [
                label for label in ASSERTION_LABELS if label in assertions
            ]
            assert entity["candidates"] == sorted(entity["candidates"])

    assertion_record = next(
        record
        for record in records
        if any(len(entity["assertions"]) > 1 for entity in record["entities"])
    )
    assertion_entities = copy.deepcopy(assertion_record["entities"])
    assertion_entity = next(
        entity for entity in assertion_entities if len(entity["assertions"]) > 1
    )
    assertion_entity["assertions"].reverse()
    _write_json(Path(assertion_record["gold_path"]), assertion_entities)

    candidate_record = next(
        record
        for record in records
        if any(len(entity["candidates"]) > 1 for entity in record["entities"])
        and record["id"] != assertion_record["id"]
    )
    candidate_entities = copy.deepcopy(candidate_record["entities"])
    candidate_entity = next(
        entity for entity in candidate_entities if len(entity["candidates"]) > 1
    )
    candidate_entity["candidates"].reverse()
    _write_json(Path(candidate_record["gold_path"]), candidate_entities)

    with pytest.raises(StressDatasetError) as exc_info:
        validate_stress_dataset(root)
    error = str(exc_info.value)
    assert "deterministic assertion order" in error
    assert "candidate codes are not sorted" in error


def test_stress_dataset_check_rejects_changed_bytes(tmp_path):
    root = tmp_path / "drifted"
    build_stress_dataset(root)
    note = root / "notes/stress-001.txt"
    note.write_bytes(note.read_bytes() + b" ")

    with pytest.raises(StressDatasetError, match="frozen dataset drift"):
        build_stress_dataset(root, check=True)


def test_assertion_stress_clears_gold_labels_and_candidates_from_inputs(
    assertion_records,
):
    original = copy.deepcopy(assertion_records)
    prepared = assertion_stress.prepare_gold_span_records(assertion_records)
    inputs = assertion_stress._gold_span_inputs(prepared[0])

    assert prepared[0]["entities"][1]["assertions"] == ["isNegated"]
    assert all(entity["candidates"] == [] for entity in prepared[0]["entities"])
    assert all(entity["assertions"] == [] for entity in inputs)
    assert all(entity["candidates"] == [] for entity in inputs)
    assert [
        (entity["text"], entity["position"], entity["type"])
        for entity in inputs
    ] == [
        (entity["text"], entity["position"], entity["type"])
        for entity in assertion_records[0]["entities"]
    ]
    assert assertion_records == original


def test_assertion_stress_rule_metrics_and_optional_llm_skip(assertion_records):
    result = assertion_stress.evaluate_stress_assertions(assertion_records)
    rule = result["arms"]["rule"]
    eligible = rule["quality_metrics"]["eligible"]

    assert result["status"] == "partial"
    assert result["execution"]["passed"] is False
    assert rule["status"] == "completed"
    assert eligible["items"] == 2
    assert eligible["assertions_score"] == pytest.approx(1.0)
    assert eligible["per_label"]["isNegated"]["support"] == 1
    assert rule["quality_metrics"]["assertion_metrics"]["scope_errors"] == {
        "count": 0,
        "examples": [],
        "examples_redacted": True,
    }
    assert result["arms"]["llm"]["status"] == "skipped"
    assert result["arms"]["llm"]["skip"]["code"] == "llm_generator_not_provided"
    assert result["arms"]["gated_llm"]["status"] == "skipped"
    assert result["execution"]["all_requested_arms_completed"] is False


def test_assertion_stress_valid_strict_and_gated_llm(assertion_records):
    generator = _PromptAwareGenerator()
    result = assertion_stress.evaluate_stress_assertions(
        assertion_records,
        generator=generator,
    )

    assert result["status"] == "completed"
    assert result["execution"]["all_requested_arms_completed"] is True
    assert result["arms"]["llm"]["status"] == "completed"
    assert result["arms"]["gated_llm"]["status"] == "completed"
    assert result["arms"]["llm"]["quality_metrics"]["eligible"][
        "assertions_score"
    ] == pytest.approx(1.0)
    assert result["arms"]["gated_llm"]["quality_metrics"]["eligible"][
        "assertions_score"
    ] == pytest.approx(1.0)
    assert len(generator.requests) == 2
    assert generator.requests[0]["required_output_ids"] == ["0", "1"]
    assert generator.requests[1]["required_output_ids"] == ["0"]
    assert all(
        set(entity) == {"id", "text", "position", "type"}
        for request in generator.requests
        for entity in request["entities"]
    )
    gate = result["arms"]["gated_llm"]["gate_analysis"]
    assert gate["selected_entities"] == 1
    assert sum(gate["outcomes"].values()) == gate["selected_entities"]
    assert "ambiguous_scope_without_rule_cue" in gate[
        "selected_reason_histogram"
    ]


def test_assertion_stress_invalid_started_llm_is_failed_without_metrics(
    assertion_records,
):
    result = assertion_stress.evaluate_stress_assertions(
        assertion_records,
        generator=_PromptAwareGenerator(invalid=True),
    )

    assert result["status"] == "failed"
    assert result["execution"]["passed"] is False
    for method in ("llm", "gated_llm"):
        arm = result["arms"][method]
        assert arm["status"] == "failed"
        assert arm["quality_metrics"] is None
        assert arm["runtime_status"]["invalid_responses"] == 1
        assert arm["runtime_status"]["fallback_documents"] == 1


def test_extraction_stress_rule_completes_when_neural_checkpoint_is_missing(
    tmp_path,
):
    text = "Bệnh nhân không sốt."
    start = text.index("sốt")
    records = [
        {
            "id": "tiny-rule-only",
            "text": text,
            "entities": [
                {
                    "text": "sốt",
                    "position": [start, start + len("sốt")],
                    "type": "TRIỆU_CHỨNG",
                    "assertions": ["isNegated"],
                    "candidates": [],
                }
            ],
        }
    ]

    result = evaluate_extraction_stress(
        records,
        model_path=tmp_path / "checkpoint-does-not-exist",
        device="cpu",
    )

    assert result["status"] == "partial"
    assert result["fallback_allowed"] is False
    assert result["arms"]["rule"]["status"] == "completed"
    assert result["arms"]["rule"]["metrics"]["text_score"] == pytest.approx(1.0)
    assert result["arms"]["neural"]["status"] == "skipped"
    assert result["arms"]["neural"]["reason_code"] == "neural_checkpoint_missing"
    assert result["arms"]["neural"]["metrics"] is None
    assert result["arms"]["rule_neural_hybrid"]["status"] == "skipped"
    assert result["arms"]["rule_neural_hybrid"]["reason_code"] == (
        "blocked_by_neural"
    )


def test_extraction_existing_invalid_checkpoint_is_structured_failure(tmp_path):
    model_path = tmp_path / "empty-checkpoint"
    model_path.mkdir()
    text = "Bệnh nhân sốt."
    start = text.index("sốt")
    records = [
        {
            "id": "invalid-checkpoint",
            "text": text,
            "entities": [
                {
                    "text": "sốt",
                    "position": [start, start + len("sốt")],
                    "type": "TRIỆU_CHỨNG",
                    "assertions": [],
                    "candidates": [],
                }
            ],
        }
    ]

    result = evaluate_extraction_stress(
        records,
        model_path=model_path,
        device="cpu",
        return_predictions=True,
    )

    assert result["status"] == "failed"
    assert result["arms"]["rule"]["status"] == "completed"
    assert result["arms"]["neural"]["status"] == "failed"
    assert result["arms"]["neural"]["reason_code"] == (
        "neural_model_load_failed"
    )
    assert result["arms"]["neural"]["fallback_used"] is False
    assert result["arms"]["rule_neural_hybrid"]["reason_code"] == (
        "blocked_by_neural_load_failure"
    )
    assert set(result["_predictions"]) == {"rule"}


def test_recursive_oom_counter_sums_flags_and_non_unit_counts():
    assert stress_pipeline._oom_count(
        {"runtime": {"oom_occurrences": 2}},
        {"arms": [{"details": {"oom": True}}, {"details": {"oom": False}}]},
    ) == 3


def test_end_to_end_missing_optional_artifacts_are_skipped_without_fallback(
    candidate_records,
    tmp_path,
):
    records, base_entities, _ = candidate_records
    report = stress_pipeline._evaluate_end_to_end_arms(
        records,
        {"rule": base_entities},
        generator=_PromptAwareGenerator(),
        llm_load={
            "status": "skipped",
            "reason_code": "llm_model_missing",
            "message": "fixture LLM is absent",
        },
        terminology_root="data/terminology/minimal",
        embedding_model_path=tmp_path / "embedding-model",
        embedding_index_root=tmp_path / "embedding-indexes",
        cross_encoder_model_path=tmp_path / "cross-encoder",
        device="cpu",
    )

    assert report["status"] == "partial"
    assert report["arms"]["rule_rule_alias"]["status"] == "completed"
    assert report["failed_arms"] == []
    assert sorted(report["skipped_arms"]) == [
        "hybrid_rule_alias",
        "neural_rule_alias",
        "rule_gated_llm_alias",
        "rule_llm_alias",
        "rule_rule_combined",
        "rule_rule_cross_encoder",
        "rule_rule_embedding",
        "rule_rule_llm_rerank",
    ]
    assert report["arms"]["rule_rule_embedding"]["reason_code"] == (
        "embedding_artifact_missing"
    )
    assert report["arms"]["rule_llm_alias"]["reason_code"] == (
        "llm_model_missing"
    )


def test_candidate_stress_all_arms_use_candidate_only_official_metrics(
    candidate_records,
):
    records, base_entities, indexes = candidate_records
    generator = _CandidateRerankGenerator()
    result = evaluate_candidate_stress(
        records,
        base_entities,
        terminology_indexes=indexes,
        embedding_linker=_StaticCandidateLinker(EMBEDDING_METHOD),
        combined_linker=_StaticCandidateLinker(COMBINED_METHOD),
        cross_scorer=_FixturePairScorer(),
        llm_generator=generator,
        embedding_device="cpu",
        cross_encoder_device="cpu",
        llm_device="cpu",
    )

    assert result["status"] == "completed"
    assert result["candidate_only"] is True
    assert result["acceptance"]["passed"] is True
    assert result["dataset"]["public_input_zip_used"] is False
    assert generator.load_calls == 1
    assert len(generator.requests) == 1
    for arm_name in result["requested_arms"]:
        arm = result["arms"][arm_name]
        metrics = arm["metrics"]
        assert arm["status"] == "completed"
        assert arm["fallback_used"] is False
        assert metrics["candidate_eligible_official_score"] == pytest.approx(1.0)
        assert metrics["official_score_simulator"]["overall"][
            "candidates_score"
        ] == pytest.approx(1.0)
        assert metrics["per_terminology"][ICD10][
            "candidate_set_jaccard"
        ] == pytest.approx(1.0)
        assert metrics["per_terminology"][RXNORM][
            "candidate_set_jaccard"
        ] == pytest.approx(1.0)
        assert metrics["ranking_metrics"]["per_terminology"][ICD10][
            "recall_at_1"
        ] == pytest.approx(1.0)
        assert metrics["ranking_metrics"]["per_terminology"][RXNORM][
            "recall_at_1"
        ] == pytest.approx(1.0)

    pool_report = result["fixed_combined_pool"]
    assert pool_report["available"] is True
    assert pool_report["immutable"] is True
    assert pool_report["same_snapshot_for_cross_and_llm"] is True
    assert len(pool_report["fingerprint_sha256"]) == 64


def test_candidate_fixed_combined_pool_is_deeply_immutable_and_deterministic(
    candidate_records,
):
    records, base_entities, indexes = candidate_records
    first = materialize_fixed_combined_pools(
        records,
        base_entities,
        _StaticCandidateLinker(COMBINED_METHOD),
        indexes,
    )
    second = materialize_fixed_combined_pools(
        records,
        base_entities,
        _StaticCandidateLinker(COMBINED_METHOD),
        indexes,
    )
    record_id = records[0]["id"]
    diagnosis = base_entities[record_id][0]
    key = (*diagnosis["position"], diagnosis["type"])

    assert fixed_pool_fingerprint(first) == fixed_pool_fingerprint(second)
    assert [candidate.code for candidate in first[record_id][key]] == [
        "J18",
        "R51",
    ]
    with pytest.raises(TypeError):
        first["new-document"] = {}
    with pytest.raises(TypeError):
        first[record_id][key] = ()
    with pytest.raises(FrozenInstanceError):
        first[record_id][key][0].score = 0.0


def test_candidate_stress_missing_optional_artifacts_are_controlled_skips(
    candidate_records,
    tmp_path,
):
    records, base_entities, indexes = candidate_records
    missing = tmp_path / "does-not-exist"
    result = evaluate_candidate_stress(
        records,
        base_entities,
        terminology_indexes=indexes,
        embedding_model_path=missing / "embedding-model",
        embedding_index_root=missing / "embedding-indexes",
        cross_encoder_model_path=missing / "cross-encoder",
        llm_model_path=missing / "llm",
        embedding_device="cpu",
        cross_encoder_device="cpu",
        llm_device="cpu",
    )

    assert result["status"] == "partial"
    assert result["arms"]["alias"]["status"] == "completed"
    for arm_name in ("embedding", "combined"):
        arm = result["arms"][arm_name]
        assert arm["status"] == "skipped"
        assert arm["reason_code"] == "embedding_artifact_missing"
        assert arm["metrics"] is None
    for arm_name in ("cross_encoder", "llm"):
        arm = result["arms"][arm_name]
        assert arm["status"] == "skipped"
        assert arm["reason_code"] == "blocked_by_combined_pool"
        assert arm["metrics"] is None
    assert result["acceptance"]["skipped_arms"] == [
        "embedding",
        "combined",
        "cross_encoder",
        "llm",
    ]
    assert result["fixed_combined_pool"]["available"] is False


def test_stress_cli_returns_nonzero_for_failed_report(monkeypatch, capsys):
    monkeypatch.setattr(
        eval_stress_pipeline,
        "evaluate_all_stress_variants",
        lambda **_kwargs: {"schema_version": "fixture-v1", "status": "failed"},
    )

    assert eval_stress_pipeline.main(["--all", "--device", "cpu"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


def test_candidate_stress_invalid_llm_fails_strict_acceptance_with_empty_penalty(
    candidate_records,
):
    records, base_entities, indexes = candidate_records
    generator = _CandidateRerankGenerator(invalid=True)
    result = evaluate_candidate_stress(
        records,
        base_entities,
        terminology_indexes=indexes,
        methods=("llm",),
        combined_linker=_StaticCandidateLinker(COMBINED_METHOD),
        llm_reranker=LLMFixedPoolReranker(generator, indexes),
        llm_device="cpu",
    )

    arm = result["arms"]["llm"]
    assert result["status"] == "partial"
    assert result["acceptance"]["passed"] is False
    assert result["acceptance"]["invalid_completed_arms"] == ["llm"]
    assert arm["status"] == "completed"
    assert arm["acceptance"]["passed"] is False
    assert arm["fallback_used"] is False
    assert arm["substitute_used"] is False
    assert arm["metrics"]["candidate_eligible_official_score"] == pytest.approx(0.0)
    assert arm["metrics"]["mismatches"]["count"] == 2
    assert arm["details"]["invalid_document_metric_action"] == (
        "empty candidates and empty ranking for the entire document"
    )
    assert arm["details"]["invalid_document_errors"][0]["code"] == (
        "invalid_json"
    )
    assert arm["details"]["runtime_and_validity"]["validity"][
        "invalid_responses"
    ] == 1


def test_nvidia_smi_snapshot_parses_csv_and_reports_malformed_rows(monkeypatch):
    calls = []

    def valid_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            returncode=0,
            stdout="0, NVIDIA GeForce RTX 3090, 555.42, 24576, 1024, 23552\n",
            stderr="",
        )

    monkeypatch.setattr(stress_runtime.subprocess, "run", valid_run)
    snapshot = stress_runtime.nvidia_smi_snapshot(0)

    assert calls[0][0][1] == "--id=0"
    assert calls[0][1] == {
        "check": False,
        "capture_output": True,
        "text": True,
        "timeout": 10,
    }
    assert snapshot["returncode"] == 0
    assert snapshot["error"] is None
    assert snapshot["gpus"] == [
        {
            "index": 0,
            "name": "NVIDIA GeForce RTX 3090",
            "driver_version": "555.42",
            "memory_total_mib": 24576,
            "memory_used_mib": 1024,
            "memory_free_mib": 23552,
        }
    ]

    monkeypatch.setattr(
        stress_runtime.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="not,a,six,column,row\n",
            stderr="",
        ),
    )
    malformed = stress_runtime.nvidia_smi_snapshot(0)
    assert malformed["gpus"] == []
    assert malformed["error"].startswith("ValueError: unexpected nvidia-smi row")


def _write_json(path, payload):
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
