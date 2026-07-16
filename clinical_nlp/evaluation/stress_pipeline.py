"""End-to-end orchestration for the frozen private-like stress benchmark."""

from __future__ import annotations

import gc
import math
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from clinical_nlp.assertions import (
    GATED_LLM_ASSERTION_METHOD,
    LLM_ASSERTION_METHOD,
    RuleBasedAssertionPredictor,
    build_assertion_predictor,
)
from clinical_nlp.evaluation.official_scorer import score_documents
from clinical_nlp.evaluation.stress_assertions import evaluate_stress_assertions
from clinical_nlp.evaluation.stress_candidates import (
    evaluate_candidate_stress,
    fixed_pool_fingerprint,
    materialize_fixed_combined_pools,
)
from clinical_nlp.evaluation.stress_dataset import (
    DEFAULT_STRESS_ROOT,
    build_stress_dataset,
    load_stress_records,
)
from clinical_nlp.evaluation.stress_extraction import evaluate_extraction_stress
from clinical_nlp.evaluation.stress_runtime import NvidiaSmiMonitor
from clinical_nlp.linking import (
    ALIAS_METHOD,
    COMBINED_METHOD,
    EMBEDDING_METHOD,
    CandidateSetLinker,
    CrossEncoderReranker,
    EMBEDDING_INDEX_FILENAMES,
    LocalCrossEncoderScorer,
    TransformerTextEncoder,
)
from clinical_nlp.linking.candidate_set import DIAGNOSIS, MEDICATION, CandidateScore
from clinical_nlp.linking.embedding import load_embedding_indexes
from clinical_nlp.llm import (
    DEFAULT_SMALL_LLM_PATH,
    LLMFixedPoolReranker,
    LLMRerankingResponseError,
    LocalTransformersLLM,
)
from clinical_nlp.terminology import build_default_terminology_indexes
from clinical_nlp.validation.official_schema import validate_file_payload


EntityKey = tuple[int, int, str]


def evaluate_all_stress_variants(
    *,
    stress_root: str | Path = DEFAULT_STRESS_ROOT,
    training_root: str | Path = "data/training",
    terminology_root: str | Path = "data/terminology/minimal",
    ner_model_path: str | Path = "models/us013-neural-ner/checkpoint-final",
    embedding_model_path: str | Path = "models/us015-multilingual-embedding/model",
    embedding_index_root: str | Path = "models/us015-multilingual-embedding/indexes",
    cross_encoder_model_path: str | Path = "models/us017-cross-encoder/checkpoint-final",
    llm_model_path: str | Path = DEFAULT_SMALL_LLM_PATH,
    llm_model_name: str = "Qwen/Qwen3-4B-Instruct-2507",
    device: str = "cuda",
    gpu_index: int = 0,
    sample_interval_ms: int = 1000,
) -> dict[str, Any]:
    """Run every available component and single-change end-to-end arm."""

    # Byte-for-byte regeneration check happens before any model sees the set.
    dataset_validation = build_stress_dataset(stress_root, check=True)
    records = tuple(load_stress_records(stress_root))
    monitor = NvidiaSmiMonitor(
        gpu_index=gpu_index,
        interval_seconds=sample_interval_ms / 1000.0,
    )
    monitor.start()
    started = time.perf_counter()
    generator: LocalTransformersLLM | None = None
    llm_load: dict[str, Any]
    try:
        extraction = evaluate_extraction_stress(
            records,
            training_root=training_root,
            terminology_root=terminology_root,
            model_path=ner_model_path,
            device=device,
            return_predictions=True,
        )
        extraction_predictions = extraction.pop("_predictions", {})
        _release_cuda_cache()

        generator = LocalTransformersLLM(
            llm_model_path,
            model_name=llm_model_name,
            device=device,
            max_input_tokens=4096,
            max_new_tokens=512,
        )
        load_started = time.perf_counter()
        if not Path(llm_model_path).is_dir():
            llm_load = {
                "status": "skipped",
                "reason_code": "llm_model_missing",
                "latency_ms": 0.0,
                "parameter_count": None,
                "model_name": llm_model_name,
                "model_path": Path(llm_model_path).as_posix(),
                "message": "configured local LLM directory is unavailable",
            }
        else:
            try:
                generator.load()
                _synchronize_cuda(device)
                llm_load = {
                    "status": "completed",
                    "reason_code": None,
                    "latency_ms": (time.perf_counter() - load_started) * 1000.0,
                    "parameter_count": generator.parameter_count,
                    "model_name": generator.model_name,
                    "model_path": Path(llm_model_path).as_posix(),
                    "uses_external_api": False,
                    "local_files_only": True,
                }
            except Exception as exc:  # Existing-but-invalid artifact is a failure.
                llm_load = {
                    "status": "failed",
                    "reason_code": "llm_model_load_failed",
                    "latency_ms": (time.perf_counter() - load_started) * 1000.0,
                    "parameter_count": None,
                    "model_name": llm_model_name,
                    "model_path": Path(llm_model_path).as_posix(),
                    "error": f"{type(exc).__name__}: {exc}",
                    "oom": "out of memory" in str(exc).casefold(),
                }

        gold_span_inputs = _gold_span_inputs(records)
        candidates = evaluate_candidate_stress(
            records,
            gold_span_inputs,
            terminology_root=terminology_root,
            llm_generator=(
                generator if llm_load["status"] == "completed" else None
            ),
            embedding_model_path=embedding_model_path,
            embedding_index_root=embedding_index_root,
            cross_encoder_model_path=cross_encoder_model_path,
            llm_model_path=llm_model_path,
            llm_model_name=llm_model_name,
            embedding_device=device,
            cross_encoder_device=device,
            llm_device=device,
        )
        _release_cuda_cache()

        assertions = evaluate_stress_assertions(
            records,
            generator=generator,
            confidence_threshold=0.8,
            max_new_tokens=256,
        )
        _release_cuda_cache()

        end_to_end = _evaluate_end_to_end_arms(
            records,
            extraction_predictions,
            generator=generator,
            llm_load=llm_load,
            terminology_root=terminology_root,
            embedding_model_path=Path(embedding_model_path),
            embedding_index_root=Path(embedding_index_root),
            cross_encoder_model_path=Path(cross_encoder_model_path),
            device=device,
        )
    finally:
        elapsed_seconds = time.perf_counter() - started
        if generator is not None:
            generator.unload()
        _release_cuda_cache()
        gpu_evidence = monitor.stop()

    comparison = _comparison_summary(extraction, assertions, candidates, end_to_end)
    status = _overall_status(extraction, assertions, candidates, end_to_end)
    return {
        "schema_version": "clinical-nlp-private-like-pipeline-eval-v1",
        "status": status,
        "dataset": {
            **dataset_validation,
            "root": Path(stress_root).as_posix(),
            "frozen_before_evaluation": dataset_validation["status"] == "verified",
            "evaluation_only": True,
            "used_for_training": False,
            "used_for_tuning": False,
            "public_test_labels_used": False,
            "public_test_pipeline_outputs_used": False,
            "input_zip_usage": "aggregate structure profile already recorded in data/training/manifest.json only",
        },
        "evaluation_design": {
            "end_to_end": (
                "single-change arms use actual extracted spans and hold the other "
                "components at rule/alias production baselines"
            ),
            "assertion_isolation": "frozen gold spans with gold assertions/candidates removed from predictor input",
            "candidate_isolation": "frozen gold spans with one immutable combined pool for both rerankers",
            "threshold_or_prompt_tuning_on_stress": False,
        },
        "extraction": extraction,
        "assertions": assertions,
        "candidates": candidates,
        "end_to_end": end_to_end,
        "comparison": comparison,
        "runtime": {
            "elapsed_seconds": elapsed_seconds,
            "device": device,
            "gpu_index": gpu_index,
            "nvidia_smi": gpu_evidence,
            "llm_load": llm_load,
            "oom_occurrences": _oom_count(
                extraction,
                assertions,
                candidates,
                end_to_end,
                llm_load,
            ),
        },
        "decision_guardrails": {
            "production_defaults_changed": False,
            "rule_extraction_default": True,
            "rule_assertion_default": True,
            "alias_candidate_default": True,
            "stress_result_may_trigger_follow_up_but_must_not_tune_this_frozen_set": True,
        },
    }


def _evaluate_end_to_end_arms(
    records: Sequence[Mapping[str, Any]],
    extraction_predictions: Mapping[
        str, Mapping[str, Sequence[Mapping[str, Any]]]
    ],
    *,
    generator: LocalTransformersLLM,
    llm_load: Mapping[str, Any],
    terminology_root: str | Path,
    embedding_model_path: Path,
    embedding_index_root: Path,
    cross_encoder_model_path: Path,
    device: str,
) -> dict[str, Any]:
    indexes = build_default_terminology_indexes(terminology_root)
    alias = CandidateSetLinker(indexes=indexes, method=ALIAS_METHOD)
    rule_assertions = RuleBasedAssertionPredictor()
    arms: dict[str, dict[str, Any]] = {}

    for extraction_name in ("rule", "neural", "rule_neural_hybrid"):
        source = extraction_predictions.get(extraction_name)
        arm_name = {
            "rule": "rule_rule_alias",
            "neural": "neural_rule_alias",
            "rule_neural_hybrid": "hybrid_rule_alias",
        }[extraction_name]
        if source is None:
            arms[arm_name] = _skipped_e2e(
                "extraction_arm_unavailable",
                f"strict extraction predictions are unavailable for {extraction_name}",
            )
            continue
        try:
            predicted, latencies = _run_document_stage(
                records,
                lambda record, entities: alias.link(
                    str(record["text"]),
                    rule_assertions.predict(str(record["text"]), entities),
                ),
                source,
                device=device,
            )
            arms[arm_name] = _completed_e2e(records, predicted, latencies, device)
        except Exception as exc:
            arms[arm_name] = _failed_e2e("pipeline_execution_failed", exc)

    rule_source = extraction_predictions.get("rule")
    if rule_source is None:
        return {
            "status": "failed",
            "arms": arms,
            "error": "rule extraction predictions are required for downstream arms",
        }

    asserted_rule: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        record_id = str(record["id"])
        asserted_rule[record_id] = rule_assertions.predict(
            str(record["text"]), rule_source[record_id]
        )

    for method, arm_name in (
        (LLM_ASSERTION_METHOD, "rule_llm_alias"),
        (GATED_LLM_ASSERTION_METHOD, "rule_gated_llm_alias"),
    ):
        if llm_load["status"] != "completed":
            if llm_load["status"] == "skipped":
                arms[arm_name] = _skipped_e2e(
                    str(llm_load.get("reason_code") or "local_llm_unavailable"),
                    str(llm_load.get("message") or "local LLM is unavailable"),
                )
            else:
                arms[arm_name] = _failed_e2e(
                    "llm_model_load_failed",
                    RuntimeError(str(llm_load.get("error") or "LLM load failed")),
                )
            continue
        try:
            predictor = build_assertion_predictor(
                method,
                generator=generator,
                baseline=RuleBasedAssertionPredictor(),
                confidence_threshold=0.8,
                max_new_tokens=256,
                fallback_on_error=False,
            )
            predicted, latencies = _run_document_stage(
                records,
                lambda record, entities, predictor=predictor: alias.link(
                    str(record["text"]),
                    predictor.predict(str(record["text"]), entities),
                ),
                rule_source,
                device=device,
            )
            runtime_reporter = getattr(predictor, "status_report", None)
            runtime = runtime_reporter() if callable(runtime_reporter) else {}
            if int(runtime.get("invalid_responses", 0)):
                raise RuntimeError("strict assertion arm produced an invalid response")
            if int(runtime.get("fallback_documents", 0)):
                raise RuntimeError("strict assertion arm used a rule fallback")
            if int(runtime.get("llm_calls", 0)) == 0:
                arms[arm_name] = _skipped_e2e(
                    (
                        "no_assertion_eligible_entities"
                        if method == LLM_ASSERTION_METHOD
                        else "no_low_confidence_entities"
                    ),
                    "the strict assertion arm made no local LLM call",
                )
                continue
            if runtime.get("effective_method") != method:
                raise RuntimeError(
                    "strict assertion arm effective method differs from request: "
                    f"{runtime.get('effective_method')!r}"
                )
            arms[arm_name] = _completed_e2e(
                records,
                predicted,
                latencies,
                device,
                details={"assertion_runtime": runtime},
            )
        except Exception as exc:
            arms[arm_name] = _failed_e2e("assertion_arm_failed", exc)

    missing_embedding = _missing_embedding_artifacts(
        embedding_model_path, embedding_index_root
    )
    if missing_embedding:
        message = "strict embedding artifact(s) missing: " + ", ".join(
            missing_embedding
        )
        arms["rule_rule_embedding"] = _skipped_e2e(
            "embedding_artifact_missing", message
        )
        arms["rule_rule_combined"] = _skipped_e2e(
            "embedding_artifact_missing", message
        )
        arms["rule_rule_cross_encoder"] = _skipped_e2e(
            "combined_pool_unavailable", message
        )
        arms["rule_rule_llm_rerank"] = _skipped_e2e(
            "combined_pool_unavailable", message
        )
    else:
        try:
            embedding, combined = _build_embedding_linkers(
                indexes,
                embedding_model_path=embedding_model_path,
                embedding_index_root=embedding_index_root,
                device=device,
            )
        except Exception as exc:
            arms["rule_rule_embedding"] = _failed_e2e(
                "embedding_setup_failed", exc
            )
            arms["rule_rule_combined"] = _failed_e2e(
                "combined_setup_failed", exc
            )
            arms["rule_rule_cross_encoder"] = _failed_e2e(
                "combined_pool_failed", exc
            )
            arms["rule_rule_llm_rerank"] = _failed_e2e(
                "combined_pool_failed", exc
            )
        else:
            for linker, arm_name in (
                (embedding, "rule_rule_embedding"),
                (combined, "rule_rule_combined"),
            ):
                try:
                    predicted, latencies = _run_document_stage(
                        records,
                        lambda record, entities, linker=linker: linker.link(
                            str(record["text"]), entities
                        ),
                        asserted_rule,
                        device=device,
                    )
                    fallback_reasons = linker.status_report().get(
                        "fallback_reasons", {}
                    )
                    if fallback_reasons:
                        raise RuntimeError(
                            f"strict {linker.method} arm used alias fallback: "
                            f"{fallback_reasons}"
                        )
                    arms[arm_name] = _completed_e2e(
                        records, predicted, latencies, device
                    )
                except Exception as exc:
                    arms[arm_name] = _failed_e2e("candidate_arm_failed", exc)

            try:
                fixed_pools = materialize_fixed_combined_pools(
                    records,
                    asserted_rule,
                    combined,
                    indexes,
                )
                pool_fingerprint = fixed_pool_fingerprint(fixed_pools)
            except Exception as exc:
                fixed_pools = None
                pool_fingerprint = None
                arms["rule_rule_cross_encoder"] = _failed_e2e(
                    "combined_pool_failed", exc
                )
                arms["rule_rule_llm_rerank"] = _failed_e2e(
                    "combined_pool_failed", exc
                )

            if fixed_pools is not None:
                _evaluate_e2e_rerankers(
                    arms,
                    records,
                    asserted_rule,
                    fixed_pools,
                    pool_fingerprint=pool_fingerprint,
                    indexes=indexes,
                    generator=generator,
                    llm_load=llm_load,
                    cross_encoder_model_path=cross_encoder_model_path,
                    device=device,
                )

    failed = [name for name, arm in arms.items() if arm["status"] == "failed"]
    skipped = [name for name, arm in arms.items() if arm["status"] == "skipped"]
    invalid = [
        name
        for name, arm in arms.items()
        if arm["status"] == "completed"
        and not arm.get("acceptance", {}).get("passed", True)
    ]
    return {
        "status": (
            "failed" if failed else ("partial" if skipped or invalid else "completed")
        ),
        "baseline": "rule_rule_alias",
        "single_change_from_baseline": True,
        "arms": arms,
        "failed_arms": failed,
        "skipped_arms": skipped,
        "invalid_completed_arms": invalid,
    }


def _build_embedding_linkers(
    indexes: Mapping[str, Any],
    *,
    embedding_model_path: Path,
    embedding_index_root: Path,
    device: str,
) -> tuple[CandidateSetLinker, CandidateSetLinker]:
    embedding_indexes = load_embedding_indexes(
        embedding_index_root,
        require_all=True,
        terminology_indexes=indexes,
    )
    encoder = TransformerTextEncoder(
        embedding_model_path,
        device=device,
        batch_size=32,
    )
    encoder.runtime_metadata()
    return (
        CandidateSetLinker(
            indexes=indexes,
            method=EMBEDDING_METHOD,
            embedding_indexes=embedding_indexes,
            embedding_encoder=encoder,
        ),
        CandidateSetLinker(
            indexes=indexes,
            method=COMBINED_METHOD,
            embedding_indexes=embedding_indexes,
            embedding_encoder=encoder,
        ),
    )


def _missing_embedding_artifacts(
    model_path: Path, index_root: Path
) -> list[str]:
    missing: list[str] = []
    if not model_path.is_dir():
        missing.append(model_path.as_posix())
    for filename in sorted(EMBEDDING_INDEX_FILENAMES.values()):
        path = index_root / filename
        if not path.is_file():
            missing.append(path.as_posix())
    return missing


def _evaluate_e2e_rerankers(
    arms: dict[str, dict[str, Any]],
    records: Sequence[Mapping[str, Any]],
    asserted_rule: Mapping[str, Sequence[Mapping[str, Any]]],
    fixed_pools: Mapping[
        str, Mapping[EntityKey, tuple[CandidateScore, ...]]
    ],
    *,
    pool_fingerprint: str,
    indexes: Mapping[str, Any],
    generator: LocalTransformersLLM,
    llm_load: Mapping[str, Any],
    cross_encoder_model_path: Path,
    device: str,
) -> None:
    if not cross_encoder_model_path.is_dir():
        arms["rule_rule_cross_encoder"] = _skipped_e2e(
            "cross_encoder_checkpoint_missing",
            "local cross-encoder directory is unavailable: "
            + cross_encoder_model_path.as_posix(),
        )
    else:
        try:
            scorer = LocalCrossEncoderScorer(
                cross_encoder_model_path,
                device=device,
                batch_size=32,
            )
            model_runtime = scorer.preflight_availability()
            cross = CrossEncoderReranker(indexes, scorer)
            predicted, latencies = _run_fixed_cross(
                records,
                asserted_rule,
                fixed_pools,
                cross,
                device=device,
            )
            arms["rule_rule_cross_encoder"] = _completed_e2e(
                records,
                predicted,
                latencies,
                device,
                details={
                    "fixed_pool_fingerprint_sha256": pool_fingerprint,
                    "model": model_runtime,
                },
            )
        except Exception as exc:
            arms["rule_rule_cross_encoder"] = _failed_e2e(
                "cross_encoder_arm_failed", exc
            )

    if llm_load["status"] == "skipped":
        arms["rule_rule_llm_rerank"] = _skipped_e2e(
            str(llm_load.get("reason_code") or "llm_model_missing"),
            str(llm_load.get("message") or "local LLM is unavailable"),
        )
        return
    if llm_load["status"] != "completed":
        arms["rule_rule_llm_rerank"] = _failed_e2e(
            "llm_model_load_failed",
            RuntimeError(str(llm_load.get("error") or "LLM load failed")),
        )
        return

    try:
        llm = LLMFixedPoolReranker(generator, indexes)
        llm.reset_status()
        predicted, latencies, invalid_documents = _run_fixed_llm(
            records,
            asserted_rule,
            fixed_pools,
            llm,
            device=device,
        )
        status = llm.status_report()
        strict_response_valid = not invalid_documents
        arms["rule_rule_llm_rerank"] = _completed_e2e(
            records,
            predicted,
            latencies,
            device,
            acceptance_passed=strict_response_valid,
            details={
                "fixed_pool_fingerprint_sha256": pool_fingerprint,
                "same_pool_as_cross_encoder": True,
                "llm_runtime_and_validity": status,
                "strict_response_valid": strict_response_valid,
                "invalid_document_ids": invalid_documents,
                "invalid_response_action": (
                    "whole-document empty candidate output; no fallback or "
                    "substitute quality"
                ),
            },
        )
    except Exception as exc:
        arms["rule_rule_llm_rerank"] = _failed_e2e(
            "llm_rerank_arm_failed", exc
        )


def _run_document_stage(
    records: Sequence[Mapping[str, Any]],
    stage: Callable[[Mapping[str, Any], Sequence[Mapping[str, Any]]], list[dict[str, Any]]],
    source: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    device: str,
) -> tuple[dict[str, list[dict[str, Any]]], list[float]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    latencies: list[float] = []
    _reset_cuda_peak(device)
    for record in records:
        record_id = str(record["id"])
        _synchronize_cuda(device)
        started = time.perf_counter()
        output = stage(record, [dict(entity) for entity in source[record_id]])
        _synchronize_cuda(device)
        latencies.append((time.perf_counter() - started) * 1000.0)
        validate_file_payload(output, raw_text=str(record["text"]))
        predictions[record_id] = output
    return predictions, latencies


def _run_fixed_cross(
    records: Sequence[Mapping[str, Any]],
    entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    fixed_pools: Mapping[str, Mapping[EntityKey, tuple[CandidateScore, ...]]],
    reranker: CrossEncoderReranker,
    *,
    device: str,
) -> tuple[dict[str, list[dict[str, Any]]], list[float]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    latencies: list[float] = []
    _reset_cuda_peak(device)
    for record in records:
        record_id = str(record["id"])
        text = str(record["text"])
        _synchronize_cuda(device)
        started = time.perf_counter()
        linked: list[dict[str, Any]] = []
        for entity in entities_by_id[record_id]:
            updated = dict(entity)
            pool = fixed_pools[record_id].get(_entity_key(entity))
            if pool is not None:
                updated = reranker.link_entity(text, entity, pool)
            else:
                updated["candidates"] = []
            linked.append(updated)
        _synchronize_cuda(device)
        latencies.append((time.perf_counter() - started) * 1000.0)
        validate_file_payload(linked, raw_text=text)
        predictions[record_id] = linked
    return predictions, latencies


def _run_fixed_llm(
    records: Sequence[Mapping[str, Any]],
    entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    fixed_pools: Mapping[str, Mapping[EntityKey, tuple[CandidateScore, ...]]],
    reranker: LLMFixedPoolReranker,
    *,
    device: str,
) -> tuple[dict[str, list[dict[str, Any]]], list[float], list[str]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    latencies: list[float] = []
    invalid_documents: list[str] = []
    _reset_cuda_peak(device)
    for record in records:
        record_id = str(record["id"])
        text = str(record["text"])
        entity_by_key = {
            _entity_key(entity): entity for entity in entities_by_id[record_id]
        }
        request = tuple(
            (entity_by_key[key], pool)
            for key, pool in sorted(fixed_pools[record_id].items())
        )
        _synchronize_cuda(device)
        started = time.perf_counter()
        try:
            result = reranker.rerank_document(text, request)
        except LLMRerankingResponseError:
            # A malformed response is a measured model-quality failure, not a
            # license to insert the combined or alias baseline. Penalize the
            # complete document with empty candidates and continue reporting.
            result = None
            invalid_documents.append(record_id)
        _synchronize_cuda(device)
        latencies.append((time.perf_counter() - started) * 1000.0)
        selected = result.selected_codes_by_key() if result is not None else {}
        linked: list[dict[str, Any]] = []
        for entity in entities_by_id[record_id]:
            updated = dict(entity)
            key = _entity_key(entity)
            if key in fixed_pools[record_id]:
                updated["candidates"] = list(selected.get(key, []))
            else:
                updated["candidates"] = []
            linked.append(updated)
        validate_file_payload(linked, raw_text=text)
        predictions[record_id] = linked
    return predictions, latencies, invalid_documents


def _completed_e2e(
    records: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    latencies: Sequence[float],
    device: str,
    *,
    acceptance_passed: bool = True,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    gold = {str(record["id"]): list(record["entities"]) for record in records}
    official = score_documents(gold, predictions).to_dict()
    total_ms = sum(latencies)
    return {
        "status": "completed",
        "reason_code": None,
        "message": None,
        "fallback_used": False,
        "substitute_used": False,
        "acceptance": {"passed": acceptance_passed},
        "metrics": {"official_score_simulator": official},
        "runtime": {
            "document_latency_p50_ms": statistics.median(latencies) if latencies else 0.0,
            "document_latency_p95_ms": _nearest_rank(latencies, 0.95),
            "latency_total_ms": total_ms,
            "documents_per_minute": len(latencies) * 60000.0 / total_ms if total_ms else 0.0,
            "peak_vram_bytes": _cuda_peak(device),
            "oom_occurrences": 0,
        },
        "details": dict(details or {}),
    }


def _failed_e2e(code: str, exc: Exception) -> dict[str, Any]:
    return {
        "status": "failed",
        "reason_code": code,
        "message": f"{type(exc).__name__}: {exc}",
        "fallback_used": False,
        "substitute_used": False,
        "acceptance": {"passed": False},
        "metrics": None,
        "runtime": None,
        "details": {"oom": "out of memory" in str(exc).casefold()},
    }


def _skipped_e2e(code: str, message: str) -> dict[str, Any]:
    return {
        "status": "skipped",
        "reason_code": code,
        "message": message,
        "fallback_used": False,
        "substitute_used": False,
        "acceptance": {"passed": False},
        "metrics": None,
        "runtime": None,
        "details": {},
    }


def _gold_span_inputs(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    return {
        str(record["id"]): [
            {
                "text": entity["text"],
                "position": list(entity["position"]),
                "type": entity["type"],
                "assertions": [],
                "candidates": [],
            }
            for entity in record["entities"]
        ]
        for record in records
    }


def _comparison_summary(
    extraction: Mapping[str, Any],
    assertions: Mapping[str, Any],
    candidates: Mapping[str, Any],
    end_to_end: Mapping[str, Any],
) -> dict[str, Any]:
    extraction_rows = {}
    for name, arm in extraction.get("arms", {}).items():
        metrics = arm.get("metrics") if isinstance(arm, Mapping) else None
        extraction_rows[name] = {
            "status": arm.get("status"),
            "text_score": metrics.get("text_score") if metrics else None,
            "micro_f1": (
                metrics["entity"]["micro"]["f1"] if metrics else None
            ),
            "false_positives": (
                sum(metrics["entity"]["per_type"][row]["fp"] for row in metrics["entity"]["per_type"])
                if metrics else None
            ),
            "false_negatives": (
                sum(metrics["entity"]["per_type"][row]["fn"] for row in metrics["entity"]["per_type"])
                if metrics else None
            ),
        }

    assertion_rows = {}
    for name, arm in assertions.get("arms", {}).items():
        quality = arm.get("quality_metrics") if isinstance(arm, Mapping) else None
        assertion_rows[name] = {
            "status": arm.get("status"),
            "eligible_assertions_score": (
                quality["eligible"]["assertions_score"] if quality else None
            ),
            "eligible_micro_f1": (
                quality["eligible"]["micro"]["f1"] if quality else None
            ),
            "eligible_exact_match": (
                quality["eligible"]["exact_match_rate"] if quality else None
            ),
        }

    candidate_rows = {}
    for name, arm in candidates.get("arms", {}).items():
        metrics = arm.get("metrics") if isinstance(arm, Mapping) else None
        candidate_rows[name] = {
            "status": arm.get("status"),
            "acceptance_passed": arm.get("acceptance", {}).get("passed"),
            "candidates_score": (
                metrics["candidate_eligible_official_score"] if metrics else None
            ),
            "icd10_score": (
                metrics["official_score_simulator"]["per_type"][DIAGNOSIS]["candidates_score"]
                if metrics else None
            ),
            "rxnorm_score": (
                metrics["official_score_simulator"]["per_type"][MEDICATION]["candidates_score"]
                if metrics else None
            ),
        }

    e2e_rows = {}
    for name, arm in end_to_end.get("arms", {}).items():
        metrics = arm.get("metrics") if isinstance(arm, Mapping) else None
        official = metrics.get("official_score_simulator") if metrics else None
        e2e_rows[name] = {
            "status": arm.get("status"),
            "acceptance_passed": arm.get("acceptance", {}).get("passed"),
            "text_score": official.get("text_score") if official else None,
            "assertions_score": official.get("assertions_score") if official else None,
            "candidates_score": official.get("candidates_score") if official else None,
            "final_score": official.get("final_score") if official else None,
        }

    return {
        "extraction": extraction_rows,
        "assertions": assertion_rows,
        "candidates": candidate_rows,
        "end_to_end_official_scores": e2e_rows,
        "recommendations": {
            "us016": (
                "Use the frozen result only to prioritize broader document-disjoint "
                "confidence calibration; do not tune the 0.8 gate on this stress set."
            ),
            "revisit_us013": (
                "Review raw-offset and long-context failures by scenario, then train "
                "on new independent data before any neural/hybrid promotion."
            ),
            "production_defaults": (
                "Remain rule extraction, rule assertions, and alias linking until a "
                "separate held-out set justifies a durable decision change."
            ),
        },
    }


def _overall_status(*reports: Mapping[str, Any]) -> str:
    statuses = {str(report.get("status")) for report in reports}
    if "failed" in statuses:
        return "failed"
    if statuses & {"partial", "skipped"}:
        return "partial"
    for report in reports:
        execution = report.get("execution")
        if isinstance(execution, Mapping) and execution.get(
            "all_requested_arms_completed"
        ) is False:
            return "partial"
        acceptance = report.get("acceptance")
        if isinstance(acceptance, Mapping) and acceptance.get("passed") is False:
            return "partial"
        arms = report.get("arms")
        if isinstance(arms, Mapping):
            for arm in arms.values():
                if not isinstance(arm, Mapping):
                    continue
                if arm.get("status") == "skipped":
                    return "partial"
                arm_acceptance = arm.get("acceptance")
                if (
                    isinstance(arm_acceptance, Mapping)
                    and arm_acceptance.get("passed") is False
                ):
                    return "partial"
    return "completed"


def _oom_count(*reports: Mapping[str, Any]) -> int:
    """Sum explicit OOM counters/flags without depending on JSON spelling."""

    def visit(value: Any) -> int:
        if isinstance(value, Mapping):
            total = 0
            for key, child in value.items():
                if key == "oom_occurrences" and isinstance(child, int):
                    total += max(0, child)
                elif key == "oom" and child is True:
                    total += 1
                else:
                    total += visit(child)
            return total
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return sum(visit(child) for child in value)
        return 0

    return sum(visit(report) for report in reports)


def _entity_key(entity: Mapping[str, Any]) -> EntityKey:
    start, end = entity["position"]
    return int(start), int(end), str(entity["type"])


def _synchronize_cuda(device: str) -> None:
    if not device.startswith("cuda"):
        return
    import torch

    torch.cuda.synchronize()


def _reset_cuda_peak(device: str) -> None:
    if not device.startswith("cuda"):
        return
    import torch

    torch.cuda.reset_peak_memory_stats()


def _cuda_peak(device: str) -> int:
    if not device.startswith("cuda"):
        return 0
    import torch

    return int(torch.cuda.max_memory_allocated())


def _release_cuda_cache() -> None:
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _nearest_rank(values: Sequence[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


__all__ = ["evaluate_all_stress_variants"]
