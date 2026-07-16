"""Assertion-only stress evaluation on validated gold spans.

This module deliberately does not load a dataset or download/load an LLM.
Callers provide already-loaded records and, optionally, one shared local LLM
generator.  Entity extraction and candidate linking are neutralized so the
reported quality measures assertion prediction only.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from clinical_nlp.assertions import (
    GATED_LLM_ASSERTION_METHOD,
    LLM_ASSERTION_METHOD,
    RULE_ASSERTION_METHOD,
    LLMFallbackAssertionPredictor,
    RuleBasedAssertionPredictor,
    build_assertion_predictor,
    evaluate_assertions,
)
from clinical_nlp.evaluation.official_scorer import score_documents
from clinical_nlp.llm import LLMGenerator
from clinical_nlp.validation.official_schema import (
    ASSERTION_ELIGIBLE_TYPES,
    ASSERTION_LABELS,
    ValidationError,
    validate_file_payload,
)


SCHEMA_VERSION = "clinical-nlp-assertion-stress-eval-v1"


@dataclass(frozen=True)
class LLMPreflightResult:
    """Availability result produced before any model generation starts."""

    available: bool
    code: str | None = None
    message: str | None = None


LLMPreflight = Callable[[LLMGenerator], LLMPreflightResult]


def evaluate_stress_assertions(
    records: Sequence[Mapping[str, Any]],
    *,
    generator: LLMGenerator | None = None,
    confidence_threshold: float = 0.8,
    max_new_tokens: int = 256,
    llm_preflight: LLMPreflight | None = None,
) -> dict[str, Any]:
    """Evaluate rule, strict LLM, and gated LLM on supplied gold spans.

    Missing optional LLM resources produce explicit skipped LLM arms.  Once an
    LLM arm starts, any generation, JSON/schema, or ID-integrity failure marks
    that arm failed and its quality metrics remain ``None``.  Safe rule
    fallback output is therefore never presented as LLM quality.
    """

    if not 0.0 <= confidence_threshold <= 1.0:
        return _failed_report(
            "invalid_configuration",
            "confidence_threshold must be within [0, 1]",
        )
    if max_new_tokens < 1:
        return _failed_report(
            "invalid_configuration",
            "max_new_tokens must be positive",
        )

    try:
        prepared = prepare_gold_span_records(records)
    except (TypeError, ValueError, ValidationError) as exc:
        return _failed_report(
            "invalid_gold_records",
            _safe_error_message(exc),
        )

    if not prepared:
        return _skipped_report("no_records", "no stress records were supplied")

    dataset = _dataset_summary(prepared)
    if dataset["eligible_entities"] == 0:
        return _skipped_report(
            "no_assertion_eligible_entities",
            "stress records contain no assertion-eligible entities",
            dataset=dataset,
        )

    inputs_by_id = {
        str(record["id"]): _gold_span_inputs(record)
        for record in prepared
    }
    gate_plan = _build_gate_plan(
        prepared,
        inputs_by_id,
        confidence_threshold=confidence_threshold,
    )

    rule_arm, rule_predictions = _run_rule_arm(prepared, inputs_by_id)
    arms: dict[str, Any] = {RULE_ASSERTION_METHOD: rule_arm}
    if rule_arm["status"] == "failed":
        arms[LLM_ASSERTION_METHOD] = _skipped_arm(
            LLM_ASSERTION_METHOD,
            "baseline_failed",
            "rule baseline failed before the LLM comparison",
        )
        arms[GATED_LLM_ASSERTION_METHOD] = _skipped_arm(
            GATED_LLM_ASSERTION_METHOD,
            "baseline_failed",
            "rule baseline failed before the LLM comparison",
            gate_analysis=_gate_analysis_without_quality(gate_plan),
        )
        return _completed_report(
            dataset,
            arms,
            confidence_threshold=confidence_threshold,
            status="failed",
        )

    preflight = _resolve_llm_preflight(generator, llm_preflight)
    if not preflight.available:
        code = preflight.code or "local_llm_unavailable"
        message = preflight.message or "optional local LLM is unavailable"
        arms[LLM_ASSERTION_METHOD] = _skipped_arm(
            LLM_ASSERTION_METHOD,
            code,
            message,
        )
        arms[GATED_LLM_ASSERTION_METHOD] = _skipped_arm(
            GATED_LLM_ASSERTION_METHOD,
            code,
            message,
            gate_analysis=_gate_analysis_without_quality(gate_plan),
        )
    else:
        assert generator is not None
        llm_arm, _ = _run_llm_arm(
            prepared,
            inputs_by_id,
            generator=generator,
            method=LLM_ASSERTION_METHOD,
            confidence_threshold=confidence_threshold,
            max_new_tokens=max_new_tokens,
        )
        arms[LLM_ASSERTION_METHOD] = llm_arm

        gated_arm, gated_predictions = _run_llm_arm(
            prepared,
            inputs_by_id,
            generator=generator,
            method=GATED_LLM_ASSERTION_METHOD,
            confidence_threshold=confidence_threshold,
            max_new_tokens=max_new_tokens,
        )
        if gated_arm["status"] == "completed":
            try:
                gated_arm["gate_analysis"] = _completed_gate_analysis(
                    prepared,
                    gate_plan,
                    rule_predictions,
                    gated_predictions,
                )
            except Exception as exc:  # noqa: BLE001 - keep report structured.
                gated_arm = _failed_arm(
                    GATED_LLM_ASSERTION_METHOD,
                    "gated_subset_analysis_failed",
                    exc,
                    runtime_status=gated_arm["runtime_status"],
                )
                gated_arm["gate_analysis"] = _gate_analysis_without_quality(
                    gate_plan
                )
        else:
            gated_arm["gate_analysis"] = _gate_analysis_without_quality(gate_plan)
        arms[GATED_LLM_ASSERTION_METHOD] = gated_arm

    arm_statuses = {arm["status"] for arm in arms.values()}
    overall_status = (
        "failed"
        if "failed" in arm_statuses
        else ("partial" if "skipped" in arm_statuses else "completed")
    )
    return _completed_report(
        dataset,
        arms,
        confidence_threshold=confidence_threshold,
        status=overall_status,
    )


def prepare_gold_span_records(
    records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Validate and copy records into a neutral assertion-evaluation view.

    Gold assertions remain available only in the returned gold view. Candidate
    codes are cleared because they are unrelated to assertion quality. Predictor
    inputs are produced separately by :func:`_gold_span_inputs`, with assertion
    labels cleared as well.
    """

    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")

    prepared: list[dict[str, Any]] = []
    seen_record_ids: set[str] = set()
    for record_index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"records[{record_index}] must be an object")
        if "id" not in record:
            raise ValueError(f"records[{record_index}].id is required")
        record_id = str(record["id"])
        if not record_id:
            raise ValueError(f"records[{record_index}].id must not be empty")
        if record_id in seen_record_ids:
            raise ValueError(
                f"duplicate record id after string conversion: {record_id}"
            )
        seen_record_ids.add(record_id)

        text = record.get("text")
        if not isinstance(text, str):
            raise TypeError(f"records[{record_index}].text must be a string")
        entities = record.get("entities")
        if not isinstance(entities, list):
            raise TypeError(f"records[{record_index}].entities must be a list")
        validate_file_payload(
            entities,
            raw_text=text,
            path=f"records[{record_index}].entities",
        )

        entity_keys: set[tuple[int, int, str]] = set()
        copied_entities: list[dict[str, Any]] = []
        for entity_index, entity in enumerate(entities):
            start, end = entity["position"]
            key = (int(start), int(end), str(entity["type"]))
            if key in entity_keys:
                raise ValueError(
                    f"records[{record_index}].entities[{entity_index}] has "
                    f"duplicate (start, end, type) key {key}"
                )
            entity_keys.add(key)
            copied_entities.append(
                {
                    "text": entity["text"],
                    "position": [int(start), int(end)],
                    "type": entity["type"],
                    "assertions": list(entity["assertions"]),
                    "candidates": [],
                }
            )

        raw_tags = record.get(
            "coverage_tags",
            record.get("stress_tags", []),
        )
        if not isinstance(raw_tags, list) or not all(
            isinstance(tag, str) and tag for tag in raw_tags
        ):
            raise TypeError(
                f"records[{record_index}].coverage_tags must be a list of "
                "non-empty strings when present"
            )
        prepared.append(
            {
                "id": record_id,
                "text": text,
                "entities": copied_entities,
                "stress_tags": list(raw_tags),
            }
        )
    return tuple(prepared)


def default_llm_preflight(generator: LLMGenerator) -> LLMPreflightResult:
    """Check optional local-path/CUDA prerequisites without loading a model."""

    model_path = getattr(generator, "model_path", None)
    if model_path is not None and not Path(model_path).is_dir():
        return LLMPreflightResult(
            False,
            "local_model_unavailable",
            "configured local LLM directory is unavailable",
        )

    if getattr(generator, "device", None) == "cuda":
        try:
            import torch
        except ImportError:
            return LLMPreflightResult(
                False,
                "cuda_runtime_unavailable",
                "CUDA runtime dependency is unavailable",
            )
        if not torch.cuda.is_available():
            return LLMPreflightResult(
                False,
                "cuda_unavailable",
                "CUDA was requested but is unavailable",
            )
    return LLMPreflightResult(True)


def _resolve_llm_preflight(
    generator: LLMGenerator | None,
    preflight: LLMPreflight | None,
) -> LLMPreflightResult:
    if generator is None:
        return LLMPreflightResult(
            False,
            "llm_generator_not_provided",
            "optional shared LLM generator was not provided",
        )
    check = preflight or default_llm_preflight
    try:
        result = check(generator)
    except Exception as exc:  # noqa: BLE001 - convert injectable setup failure.
        return LLMPreflightResult(
            False,
            "llm_preflight_failed",
            f"LLM preflight raised {type(exc).__name__}",
        )
    if not isinstance(result, LLMPreflightResult):
        return LLMPreflightResult(
            False,
            "invalid_llm_preflight_result",
            "LLM preflight did not return LLMPreflightResult",
        )
    return result


def _run_rule_arm(
    records: Sequence[Mapping[str, Any]],
    inputs_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    predictor = RuleBasedAssertionPredictor()
    try:
        predictions = _predict_records(records, inputs_by_id, predictor)
        quality = _quality_report(records, predictions)
    except Exception as exc:  # noqa: BLE001 - return a structured arm failure.
        return (
            _failed_arm(
                RULE_ASSERTION_METHOD,
                "rule_evaluation_failed",
                exc,
                runtime_status=_rule_runtime_status(len(records)),
            ),
            {},
        )
    return (
        {
            "status": "completed",
            "method": RULE_ASSERTION_METHOD,
            "quality_metrics": quality,
            "runtime_status": _rule_runtime_status(len(records)),
        },
        predictions,
    )


def _run_llm_arm(
    records: Sequence[Mapping[str, Any]],
    inputs_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    generator: LLMGenerator,
    method: str,
    confidence_threshold: float,
    max_new_tokens: int,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    predictor = build_assertion_predictor(
        method,
        generator=generator,
        baseline=RuleBasedAssertionPredictor(),
        confidence_threshold=confidence_threshold,
        max_new_tokens=max_new_tokens,
        fallback_on_error=False,
    )
    assert isinstance(predictor, LLMFallbackAssertionPredictor)
    try:
        predictions = _predict_records(records, inputs_by_id, predictor)
    except Exception as exc:  # noqa: BLE001 - started arm must fail, not skip.
        return (
            _failed_arm(
                method,
                "llm_assertion_execution_failed",
                exc,
                runtime_status=predictor.status_report(),
            ),
            {},
        )

    runtime = predictor.status_report()
    if int(runtime["invalid_responses"]) > 0:
        return (
            {
                "status": "failed",
                "method": method,
                "error": {
                    "code": "invalid_llm_response",
                    "type": "AssertionResponseValidationFailure",
                    "message": "one or more started LLM calls were invalid",
                },
                "quality_metrics": None,
                "runtime_status": runtime,
            },
            {},
        )
    if int(runtime["llm_calls"]) == 0:
        return (
            _skipped_arm(
                method,
                "no_low_confidence_entities",
                "the configured gate selected no eligible entities",
                runtime_status=runtime,
            ),
            {},
        )

    try:
        quality = _quality_report(records, predictions)
    except Exception as exc:  # noqa: BLE001 - keep a started arm structured.
        return (
            _failed_arm(
                method,
                "llm_assertion_scoring_failed",
                exc,
                runtime_status=runtime,
            ),
            {},
        )
    return (
        {
            "status": "completed",
            "method": method,
            "quality_metrics": quality,
            "runtime_status": runtime,
        },
        predictions,
    )


def _predict_records(
    records: Sequence[Mapping[str, Any]],
    inputs_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    predictor: Any,
) -> dict[str, list[dict[str, Any]]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        record_id = str(record["id"])
        predictions[record_id] = predictor.predict(
            str(record["text"]),
            [copy.deepcopy(entity) for entity in inputs_by_id[record_id]],
        )
    return predictions


def _gold_span_inputs(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "text": entity["text"],
            "position": list(entity["position"]),
            "type": entity["type"],
            "assertions": [],
            "candidates": [],
        }
        for entity in record["entities"]
    ]


def _quality_report(
    records: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    assertion_metrics = evaluate_assertions(records, predictions)
    redacted_metrics = copy.deepcopy(assertion_metrics)
    redacted_metrics["scope_errors"]["examples"] = []
    redacted_metrics["scope_errors"]["examples_redacted"] = True

    gold_documents = {
        str(record["id"]): list(record["entities"])
        for record in records
    }
    official = score_documents(gold_documents, predictions).to_dict()
    per_label = {
        label: {
            key: assertion_metrics["eligible_per_label"][label][key]
            for key in (
                "support",
                "predicted_support",
                "precision",
                "recall",
                "f1",
            )
        }
        for label in ASSERTION_LABELS
    }
    return {
        "entity_source": "gold_spans",
        "extraction_executed": False,
        "candidate_linking_executed": False,
        "official_score_simulator": {
            "component": "assertions_score",
            "overall": {
                "assertions_score": official["assertions_score"],
                "items": official["items"],
            },
            "per_type": {
                entity_type: {
                    "assertions_score": row["assertions_score"],
                    "items": row["items"],
                }
                for entity_type, row in official["per_type"].items()
            },
            "final_score_reported": False,
        },
        "eligible": {
            "items": assertion_metrics["eligible_items"],
            "assertions_score": assertion_metrics["eligible_assertions_score"],
            "exact_match_count": assertion_metrics["exact_match_count"],
            "exact_match_rate": assertion_metrics["exact_match_rate"],
            "micro": assertion_metrics["micro"],
            "macro_f1": assertion_metrics["macro_f1"],
            "supported_macro_f1": assertion_metrics["supported_macro_f1"],
            "per_label": per_label,
        },
        "assertion_metrics": redacted_metrics,
    }


def _build_gate_plan(
    records: Sequence[Mapping[str, Any]],
    inputs_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    confidence_threshold: float,
) -> dict[str, Any]:
    baseline = RuleBasedAssertionPredictor()
    selected_by_id: dict[str, tuple[int, ...]] = {}
    all_reasons: Counter[str] = Counter()
    selected_reasons: Counter[str] = Counter()
    eligible_count = 0
    for record in records:
        record_id = str(record["id"])
        diagnostics = baseline.predict_with_diagnostics(
            str(record["text"]),
            inputs_by_id[record_id],
        ).diagnostics
        selected: list[int] = []
        for diagnostic in diagnostics:
            if not diagnostic.eligible:
                continue
            eligible_count += 1
            all_reasons[diagnostic.reason] += 1
            if diagnostic.confidence < confidence_threshold:
                selected.append(diagnostic.entity_index)
                selected_reasons[diagnostic.reason] += 1
        selected_by_id[record_id] = tuple(selected)
    return {
        "confidence_threshold": confidence_threshold,
        "comparison": "confidence < threshold",
        "eligible_entities": eligible_count,
        "selected_entities": sum(len(value) for value in selected_by_id.values()),
        "selected_by_id": selected_by_id,
        "confidence_reason_histogram": dict(sorted(all_reasons.items())),
        "selected_reason_histogram": dict(sorted(selected_reasons.items())),
    }


def _completed_gate_analysis(
    records: Sequence[Mapping[str, Any]],
    gate_plan: Mapping[str, Any],
    rule_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    gated_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    selected_records: list[dict[str, Any]] = []
    selected_predictions: dict[str, list[dict[str, Any]]] = {}
    outcomes = Counter({"corrected": 0, "harmed": 0, "unchanged": 0})
    unchanged_breakdown = Counter({"correct": 0, "wrong": 0})
    for record in records:
        record_id = str(record["id"])
        selected_indices = gate_plan["selected_by_id"][record_id]
        if not selected_indices:
            continue
        selected_records.append(
            {
                "id": record_id,
                "text": record["text"],
                "entities": [
                    copy.deepcopy(record["entities"][index])
                    for index in selected_indices
                ],
            }
        )
        selected_predictions[record_id] = [
            copy.deepcopy(gated_predictions[record_id][index])
            for index in selected_indices
        ]
        for index in selected_indices:
            gold = set(record["entities"][index]["assertions"])
            baseline = set(rule_predictions[record_id][index]["assertions"])
            gated = set(gated_predictions[record_id][index]["assertions"])
            before_correct = baseline == gold
            after_correct = gated == gold
            if not before_correct and after_correct:
                outcomes["corrected"] += 1
            elif before_correct and not after_correct:
                outcomes["harmed"] += 1
            elif before_correct:
                outcomes["unchanged"] += 1
                unchanged_breakdown["correct"] += 1
            else:
                outcomes["unchanged"] += 1
                unchanged_breakdown["wrong"] += 1

    subset_quality = (
        _quality_report(selected_records, selected_predictions)
        if selected_records
        else None
    )
    return {
        **_gate_analysis_without_quality(gate_plan),
        "outcomes": dict(outcomes),
        "unchanged_breakdown": dict(unchanged_breakdown),
        "selected_subset_quality": subset_quality,
    }


def _gate_analysis_without_quality(gate_plan: Mapping[str, Any]) -> dict[str, Any]:
    eligible = int(gate_plan["eligible_entities"])
    selected = int(gate_plan["selected_entities"])
    return {
        "confidence_threshold": gate_plan["confidence_threshold"],
        "comparison": gate_plan["comparison"],
        "eligible_entities": eligible,
        "selected_entities": selected,
        "invocation_rate": selected / eligible if eligible else 0.0,
        "confidence_reason_histogram": dict(
            gate_plan["confidence_reason_histogram"]
        ),
        "selected_reason_histogram": dict(gate_plan["selected_reason_histogram"]),
        "outcomes": None,
        "selected_subset_quality": None,
    }


def _dataset_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    entities = [entity for record in records for entity in record["entities"]]
    eligible = [
        entity for entity in entities if entity["type"] in ASSERTION_ELIGIBLE_TYPES
    ]
    label_support = Counter(
        label for entity in eligible for label in entity["assertions"]
    )
    tag_counts = Counter(
        tag for record in records for tag in record.get("stress_tags", [])
    )
    canonical = json.dumps(
        records,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "records_fingerprint_sha256": hashlib.sha256(canonical).hexdigest(),
        "documents": len(records),
        "entities": len(entities),
        "eligible_entities": len(eligible),
        "positive_assertion_entities": sum(
            bool(entity["assertions"]) for entity in eligible
        ),
        "multi_label_entities": sum(
            len(entity["assertions"]) > 1 for entity in eligible
        ),
        "per_label_support": {
            label: label_support[label] for label in ASSERTION_LABELS
        },
        "stress_tag_counts": dict(sorted(tag_counts.items())),
        "raw_examples_reported": False,
        "official_test_usage": "forbidden",
    }


def _rule_runtime_status(documents: int) -> dict[str, Any]:
    return {
        "requested_method": RULE_ASSERTION_METHOD,
        "effective_method": RULE_ASSERTION_METHOD,
        "documents_seen": documents,
        "llm_calls": 0,
        "invalid_responses": 0,
        "fallback_invocation_rate": 0.0,
        "json_schema_validity_rate": 1.0,
        "batch_id_integrity_failure_rate": 0.0,
        "runtime": {
            "generated_tokens": 0,
            "average_generated_tokens": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "peak_vram_bytes": 0,
        },
    }


def _skipped_runtime_status(method: str) -> dict[str, Any]:
    return {
        "requested_method": method,
        "effective_method": None,
        "documents_seen": 0,
        "llm_calls": 0,
        "invalid_responses": 0,
        "fallback_invocation_rate": 0.0,
        "json_schema_validity_rate": None,
        "batch_id_integrity_failure_rate": None,
        "runtime": None,
    }


def _skipped_arm(
    method: str,
    code: str,
    message: str,
    *,
    runtime_status: Mapping[str, Any] | None = None,
    gate_analysis: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    arm: dict[str, Any] = {
        "status": "skipped",
        "method": method,
        "skip": {"code": code, "message": message},
        "quality_metrics": None,
        "runtime_status": dict(runtime_status or _skipped_runtime_status(method)),
    }
    if gate_analysis is not None:
        arm["gate_analysis"] = dict(gate_analysis)
    return arm


def _failed_arm(
    method: str,
    code: str,
    exc: Exception,
    *,
    runtime_status: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": "failed",
        "method": method,
        "error": {
            "code": code,
            "type": type(exc).__name__,
            "message": "arm execution failed; raw model/data content is redacted",
        },
        "quality_metrics": None,
        "runtime_status": dict(runtime_status),
    }


def _completed_report(
    dataset: Mapping[str, Any],
    arms: Mapping[str, Any],
    *,
    confidence_threshold: float,
    status: str,
) -> dict[str, Any]:
    completed = [name for name, arm in arms.items() if arm["status"] == "completed"]
    skipped = [name for name, arm in arms.items() if arm["status"] == "skipped"]
    failed = [name for name, arm in arms.items() if arm["status"] == "failed"]
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "dataset": dict(dataset),
        "configuration": {
            "entity_source": "gold_spans",
            "gold_assertions_removed_from_predictor_input": True,
            "gold_candidates_neutralized": True,
            "confidence_threshold": confidence_threshold,
            "threshold_comparison": "confidence < threshold",
            "final_threshold_owner": "US-016",
            "raw_examples_reported": False,
        },
        "arms": dict(arms),
        "execution": {
            "completed_arms": completed,
            "skipped_arms": skipped,
            "failed_arms": failed,
            "all_requested_arms_completed": not skipped and not failed,
            "passed": not skipped and not failed,
        },
    }


def _failed_report(code: str, message: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "failed",
        "dataset": None,
        "arms": {},
        "error": {"code": code, "message": message},
        "execution": {
            "completed_arms": [],
            "skipped_arms": [],
            "failed_arms": [],
            "all_requested_arms_completed": False,
            "passed": False,
        },
    }


def _skipped_report(
    code: str,
    message: str,
    *,
    dataset: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "skipped",
        "dataset": dict(dataset) if dataset is not None else None,
        "arms": {},
        "skip": {"code": code, "message": message},
        "execution": {
            "completed_arms": [],
            "skipped_arms": [
                RULE_ASSERTION_METHOD,
                LLM_ASSERTION_METHOD,
                GATED_LLM_ASSERTION_METHOD,
            ],
            "failed_arms": [],
            "all_requested_arms_completed": False,
            "passed": False,
        },
    }


def _safe_error_message(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return f"gold record validation failed with {len(exc.issues)} issue(s)"
    if isinstance(exc, TypeError):
        return "gold records have an invalid shape; raw values are redacted"
    return "gold records violate integrity constraints; raw values are redacted"


# Readable alias for callers that prefer the noun order used by CLI names.
evaluate_assertion_stress = evaluate_stress_assertions
