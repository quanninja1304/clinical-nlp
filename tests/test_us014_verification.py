import json
from types import SimpleNamespace

import pytest

from clinical_nlp.assertions import (
    GATED_LLM_ASSERTION_METHOD,
    LLM_ASSERTION_METHOD,
)
from clinical_nlp.linking import CandidateScore
from clinical_nlp.linking.candidate_set import DIAGNOSIS
from clinical_nlp.llm import GenerationResult
from clinical_nlp.terminology import ICD10, build_default_terminology_indexes
from scripts.verify import check_us014 as check_us014_module
from scripts.verify import eval_assertions as eval_assertions_module
from scripts.verify import eval_candidate_linking as candidate_eval_module


class SchemaFollowingGenerator:
    model_name = "fixture-local-llm"
    parameter_count = 4

    def __init__(self):
        self.calls = []

    def generate(self, system_prompt, user_prompt, *, max_new_tokens=None):
        request = json.loads(user_prompt)
        self.calls.append(request)
        response = {
            entity["id"]: {
                "isNegated": False,
                "isFamily": False,
                "isHistorical": False,
            }
            for entity in request["entities"]
        }
        return GenerationResult(
            text=json.dumps(response),
            input_tokens=10,
            generated_tokens=5,
            latency_seconds=0.01,
            peak_vram_bytes=123,
            model_name=self.model_name,
        )


def test_check_us014_bundle_runs_every_required_command_with_one_cuda_contract(
    tmp_path,
    monkeypatch,
):
    commands = []
    monkeypatch.setattr(
        check_us014_module,
        "_run",
        lambda command: commands.append(tuple(command)) or 0,
    )
    small = tmp_path / "small"
    ceiling = tmp_path / "ceiling"
    cross = tmp_path / "cross"

    returncode = check_us014_module.main(
        [
            "--root",
            "fixture-training",
            "--terminology-root",
            "fixture-terminology",
            "--small-model-path",
            str(small),
            "--ceiling-model-path",
            str(ceiling),
            "--cross-encoder-model-path",
            str(cross),
            "--device",
            "cuda",
            "--skip-ceiling",
        ]
    )

    assert returncode == 0
    assert commands[0][1:] == ("-m", "pytest", "tests")
    assert commands[-1] == ("git", "diff", "--check")
    scripts = [command[1] for command in commands if len(command) > 1]
    for required in (
        "scripts/verify/check_runtime_constraints.py",
        "scripts/verify/check_test_set_leakage.py",
        "scripts/verify/eval_llm_adapter_benchmark.py",
        "scripts/verify/eval_candidate_linking.py",
        "scripts/verify/measure_pipeline_coresidency_vram.py",
    ):
        assert required in scripts

    assertion_commands = [
        command
        for command in commands
        if len(command) > 1
        and command[1] == "scripts/verify/eval_assertions.py"
    ]
    assert [
        command[command.index("--method") + 1]
        for command in assertion_commands
    ] == ["rule", "llm", "gated_llm"]
    candidate_command = next(
        command
        for command in commands
        if len(command) > 1
        and command[1] == "scripts/verify/eval_candidate_linking.py"
    )
    assert candidate_command[candidate_command.index("--device") + 1] == "cuda"
    assert candidate_command[
        candidate_command.index("--cross-encoder-device") + 1
    ] == "cuda"
    assert candidate_command[candidate_command.index("--llm-device") + 1] == "cuda"
    assert str(cross) in candidate_command
    assert str(small) in candidate_command

    coresidency_command = next(
        command
        for command in commands
        if len(command) > 1
        and command[1] == "scripts/verify/measure_pipeline_coresidency_vram.py"
    )
    assert coresidency_command[coresidency_command.index("--device") + 1] == "cuda"
    assert str(cross) in coresidency_command
    benchmark_command = next(
        command
        for command in commands
        if len(command) > 1
        and command[1] == "scripts/verify/eval_llm_adapter_benchmark.py"
    )
    assert "--skip-ceiling" in benchmark_command


def test_check_us014_bundle_rejects_cpu_and_stops_on_first_failure(monkeypatch):
    with pytest.raises(SystemExit) as invalid_device:
        check_us014_module.main(["--device", "cpu"])
    assert invalid_device.value.code == 2

    commands = []

    def fail_runtime_guard(command):
        commands.append(tuple(command))
        return 9 if len(commands) == 2 else 0

    monkeypatch.setattr(check_us014_module, "_run", fail_runtime_guard)

    assert check_us014_module.main(["--device", "cuda"]) == 9
    assert len(commands) == 2
    assert commands[1][1] == "scripts/verify/check_runtime_constraints.py"


def test_check_us014_bundle_propagates_new_rerank_acceptance_failure(monkeypatch):
    commands = []

    def fail_candidate_comparison(command):
        command = tuple(command)
        commands.append(command)
        return (
            1
            if len(command) > 1
            and command[1] == "scripts/verify/eval_candidate_linking.py"
            else 0
        )

    monkeypatch.setattr(check_us014_module, "_run", fail_candidate_comparison)

    assert check_us014_module.main(["--device", "cuda", "--skip-ceiling"]) == 1
    assert any(
        len(command) > 1
        and command[1] == "scripts/verify/eval_candidate_linking.py"
        for command in commands
    )
    assert not any(
        len(command) > 1
        and command[1] == "scripts/verify/measure_pipeline_coresidency_vram.py"
        for command in commands
    )
    assert ("git", "diff", "--check") not in commands


def test_assertion_evaluator_exercises_real_adapter_interface_without_fallback():
    generator = SchemaFollowingGenerator()

    report = eval_assertions_module.evaluate_assertion_method(
        method=LLM_ASSERTION_METHOD,
        splits=("dev",),
        generator=generator,
        device="cpu",
    )

    assert report["requested_method"] == LLM_ASSERTION_METHOD
    assert report["dataset"]["splits"] == ["dev"]
    assert report["adapter"]["llm_calls"] == 2
    assert report["adapter"]["json_schema_validity_rate"] == 1.0
    assert report["adapter"]["batch_id_integrity_failure_rate"] == 0.0
    assert report["acceptance"]["requested_method_exercised"] is True
    assert all(
        set(request) == {"text", "entities", "required_output_ids"}
        for request in generator.calls
    )


def test_gated_evaluator_reports_non_always_llm_initial_gate():
    generator = SchemaFollowingGenerator()

    report = eval_assertions_module.evaluate_assertion_method(
        method=GATED_LLM_ASSERTION_METHOD,
        splits=("dev",),
        generator=generator,
        device="cpu",
        confidence_threshold=0.8,
    )

    assert report["adapter"]["eligible_entities"] == 3
    assert report["adapter"]["gated_entities"] == 1
    assert report["adapter"]["fallback_invocation_rate"] == 1 / 3
    assert report["gate_design"]["near_always_llm"] is False


def test_assertion_cli_missing_local_model_is_controlled_error(tmp_path, capsys):
    returncode = eval_assertions_module.main(
        [
            "--method",
            "llm",
            "--splits",
            "dev",
            "--model-path",
            str(tmp_path / "missing"),
            "--device",
            "cpu",
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    # Safe runtime behavior returns rule output, while strict evaluation marks
    # the requested LLM arm as unexercised instead of fabricating LLM metrics.
    assert returncode == 1
    assert captured.err == ""
    assert payload["adapter"]["generation_failures"] == 2
    assert payload["acceptance"]["requested_method_exercised"] is False


def test_fixed_pool_fingerprint_is_deterministic_and_order_sensitive():
    key = (1, 3, "CHẨN_ĐOÁN")
    first = CandidateScore("J18", 0.9, "icd10", "a")
    second = CandidateScore("R51", 0.8, "icd10", "b")
    pools = {"doc": {key: (first, second)}}

    fingerprint = candidate_eval_module._fixed_pool_fingerprint(pools)

    assert fingerprint == candidate_eval_module._fixed_pool_fingerprint(pools)
    assert fingerprint != candidate_eval_module._fixed_pool_fingerprint(
        {"doc": {key: (second, first)}}
    )
    assert len(fingerprint) == 64


def test_materialized_fixed_pool_is_deeply_read_only_and_rejects_duplicate_keys():
    raw_text = "Chẩn đoán viêm phổi."
    start = raw_text.index("viêm phổi")
    entity = {
        "text": "viêm phổi",
        "position": [start, start + len("viêm phổi")],
        "type": DIAGNOSIS,
        "assertions": [],
        "candidates": [],
    }
    candidate = CandidateScore("J18", 0.9, ICD10, "fixture")

    class PoolLinker:
        fallback_reasons = {}

        def retrieval_pool(self, input_entity):
            assert input_entity is entity
            return (candidate,)

    records = ({"id": "doc", "text": raw_text, "entities": [entity]},)
    fixed = candidate_eval_module._materialize_fixed_pools(
        records,
        {"doc": [entity]},
        PoolLinker(),
    )
    key = (*entity["position"], DIAGNOSIS)

    assert fixed["doc"][key] == (candidate,)
    with pytest.raises(TypeError):
        fixed["other"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        fixed["doc"][key] = ()  # type: ignore[index]

    with pytest.raises(
        candidate_eval_module.EvaluationSetupError,
        match="duplicate linkable entity key",
    ):
        candidate_eval_module._materialize_fixed_pools(
            records,
            {"doc": [entity, dict(entity)]},
            PoolLinker(),
        )


def test_both_rerank_helpers_receive_identical_fixed_pool_tuple_objects():
    raw_text = "Chẩn đoán viêm phổi."
    start = raw_text.index("viêm phổi")
    entity = {
        "text": "viêm phổi",
        "position": [start, start + len("viêm phổi")],
        "type": DIAGNOSIS,
        "assertions": [],
        "candidates": [],
    }
    key = (*entity["position"], DIAGNOSIS)
    pool = (CandidateScore("J18", 0.9, ICD10, "fixture"),)
    fixed = {"doc": {key: pool}}
    records = ({"id": "doc", "text": raw_text, "entities": [entity]},)
    entities_by_id = {"doc": [entity]}
    seen = {}

    class CrossReranker:
        terminology_indexes = build_default_terminology_indexes()
        configs = {
            ICD10: SimpleNamespace(score_threshold=0.0, max_candidates=5)
        }

        def rank(self, text, input_entity, input_pool):
            assert text == raw_text and input_entity is entity
            seen["cross"] = input_pool
            return (SimpleNamespace(code="J18", relevance_score=1.0),)

    class LLMReranker:
        def rerank_document(self, text, request):
            assert text == raw_text
            seen["llm"] = request[0][1]
            return SimpleNamespace(
                selected_codes_by_key=lambda: {key: ["J18"]},
                ranked_codes_by_key=lambda: {key: ["J18"]},
            )

    candidate_eval_module._link_cross_encoder_fixed_pools(
        records,
        entities_by_id,
        fixed_pools=fixed,
        reranker=CrossReranker(),
        device="cpu",
    )
    candidate_eval_module._link_llm_fixed_pools(
        records,
        entities_by_id,
        fixed_pools=fixed,
        reranker=LLMReranker(),
        device="cpu",
    )

    assert seen["cross"] is pool
    assert seen["llm"] is pool


def test_comparison_acceptance_rejects_partial_generation_failure():
    status = {
        "documents": {
            "attempted": 2,
            "succeeded": 1,
            "generation_failures": 1,
        },
        "validity": {
            "responses_received": 1,
            "schema_valid_responses": 1,
            "batch_id_integrity_failures": 0,
            "candidate_id_integrity_failures": 0,
        },
    }

    acceptance = candidate_eval_module._llm_comparison_acceptance(
        status,
        [{"record_id": "failed"}],
    )

    assert acceptance["llm_exercised"] is True
    assert acceptance["strict_json_schema_validity_passed"] is False
    assert acceptance["passed"] is False


def test_comparison_preloads_both_models_before_document_timing(
    tmp_path,
    monkeypatch,
):
    raw_text = "Chẩn đoán viêm phổi."
    start = raw_text.index("viêm phổi")
    entity = {
        "text": "viêm phổi",
        "position": [start, start + len("viêm phổi")],
        "type": DIAGNOSIS,
        "assertions": [],
        "candidates": ["J18"],
    }
    records = ({"id": "doc", "text": raw_text, "entities": [entity]},)
    base_entity = {**entity, "candidates": []}
    candidate = CandidateScore("J18", 0.9, ICD10, "fixture")
    events = []

    class PoolLinker:
        fallback_reasons = {}

        def retrieval_pool(self, input_entity):
            assert input_entity is base_entity
            return (candidate,)

    class FakeCrossScorer:
        model_id = "fixture-cross"

        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.loaded = False

        def preflight_availability(self):
            events.append("cross_preflight")

        def runtime_metadata(self):
            self.loaded = True
            events.append("cross_load")
            return {
                "model_id": self.model_id,
                "parameter_count": 1,
                "uses_external_api": False,
            }

        def score(self, pairs):
            assert self.loaded is True
            events.append("cross_score")
            return [0.9] * len(pairs)

    class FakeGenerator:
        model_name = "fixture-llm"

        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.loaded = False
            self.parameter_count = 4

        def load(self):
            self.loaded = True
            events.append("llm_load")

        def generate(self, system_prompt, user_prompt, *, max_new_tokens=None):
            del system_prompt, user_prompt, max_new_tokens
            assert self.loaded is True
            events.append("llm_generate")
            return GenerationResult(
                text=json.dumps(
                    {"e0": {"ranking": ["c0"], "selected": ["c0"]}}
                ),
                input_tokens=10,
                generated_tokens=5,
                latency_seconds=0.01,
                peak_vram_bytes=123,
                model_name=self.model_name,
            )

    llm_path = tmp_path / "llm"
    llm_path.mkdir()
    args = SimpleNamespace(
        root="data/training",
        cross_encoder_model_path="fixture-cross",
        cross_encoder_device="cpu",
        cross_encoder_batch_size=8,
        cross_encoder_max_length=64,
        llm_model_path=str(llm_path),
        llm_model_name="fixture-llm",
        llm_device="cpu",
        llm_max_input_tokens=256,
        llm_max_new_tokens=64,
    )
    monkeypatch.setattr(
        candidate_eval_module,
        "LocalCrossEncoderScorer",
        FakeCrossScorer,
    )
    monkeypatch.setattr(
        candidate_eval_module,
        "LocalTransformersLLM",
        FakeGenerator,
    )

    report = candidate_eval_module._run_llm_cross_encoder_comparison(
        args=args,
        records=records,
        base_entities_by_id={"doc": [base_entity]},
        pool_linker=PoolLinker(),
        terminology_indexes=build_default_terminology_indexes(),
        splits=("dev",),
    )

    assert events.index("cross_load") < events.index("cross_score")
    assert events.index("llm_load") < events.index("llm_generate")
    assert report["cross_encoder"]["runtime"][
        "model_preloaded_before_document_timing"
    ] is True
    assert report["llm"]["model_preloaded_before_document_timing"] is True
    assert report["llm"]["document_rerank_runtime"]["document_calls"] == 1
    assert report["acceptance"]["passed"] is True
