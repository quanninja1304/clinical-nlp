"""Strict extraction-arm evaluation on the frozen private-like stress set."""

from __future__ import annotations

import math
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from clinical_nlp.evaluation.official_scorer import score_documents
from clinical_nlp.extraction import (
    build_default_extractor,
    build_neural_extractor,
    evaluate_extraction,
    extract_lab_prepass_entities,
    merge_rule_priority,
)
from clinical_nlp.validation.official_schema import validate_file_payload


def evaluate_extraction_stress(
    records: Sequence[Mapping[str, Any]],
    *,
    training_root: str | Path = "data/training",
    terminology_root: str | Path = "data/terminology/minimal",
    model_path: str | Path = "models/us013-neural-ner/checkpoint-final",
    device: str = "cuda",
    max_length: int = 512,
    stride: int = 128,
    batch_size: int = 8,
    confidence_threshold: float = 0.0,
    return_predictions: bool = False,
) -> dict[str, Any]:
    """Evaluate rule, strict neural, and cached-output strict hybrid arms.

    The neural model is loaded once and executed once per stress document.
    Hybrid output is derived from the exact cached rule/neural predictions, so
    the quality comparison never hides a second model instance or fallback.
    """

    ordered = tuple(records)
    _validate_records(ordered)
    rule = build_default_extractor(
        training_root=training_root,
        terminology_root=terminology_root,
    )

    rule_predictions: dict[str, list[dict[str, Any]]] = {}
    rule_latencies: list[float] = []
    for record in ordered:
        record_id = str(record["id"])
        text = str(record["text"])
        started = time.perf_counter()
        predicted = rule.extract(text)
        rule_latencies.append((time.perf_counter() - started) * 1000.0)
        validate_file_payload(predicted, raw_text=text, path=f"{record_id}.rule")
        rule_predictions[record_id] = predicted

    arms: dict[str, dict[str, Any]] = {
        "rule": _completed_arm(
            ordered,
            rule_predictions,
            latencies_ms=rule_latencies,
            load_latency_ms=0.0,
            peak_vram_bytes=0,
            parameter_count=0,
        )
    }

    skip = _neural_skip_reason(Path(model_path), device)
    if skip is not None:
        skipped = _skipped_arm(skip[0], skip[1])
        arms["neural"] = skipped
        arms["rule_neural_hybrid"] = _skipped_arm(
            "blocked_by_neural",
            "strict hybrid requires the same strict neural predictions: " + skip[1],
        )
        result = {
            "status": "partial",
            "same_frozen_records": True,
            "fallback_allowed": False,
            "arms": arms,
            "runtime": {"device": device, "model_path": Path(model_path).as_posix()},
        }
        if return_predictions:
            result["_predictions"] = {"rule": rule_predictions}
        return result

    load_started = time.perf_counter()
    try:
        neural = build_neural_extractor(
            model_path,
            device=device,
            max_length=max_length,
            stride=stride,
            batch_size=batch_size,
            confidence_threshold=confidence_threshold,
        )
        torch = _torch_module()
        if torch is not None and device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        # This independently authored warm-up sentence is not part of the
        # scored set and only separates lazy checkpoint load from latency.
        neural.extract("Ghi nhận hành chính ổn định.")
        if torch is not None and device.startswith("cuda"):
            torch.cuda.synchronize()
        load_latency_ms = (time.perf_counter() - load_started) * 1000.0
        parameter_count = _parameter_count(neural)
    except Exception as exc:
        failure = {
            "status": "failed",
            "reason_code": "neural_model_load_failed",
            "message": f"{type(exc).__name__}: {exc}",
            "metrics": None,
            "fallback_used": False,
            "substitute_used": False,
            "runtime": {
                "load_latency_ms": (time.perf_counter() - load_started) * 1000.0,
                "oom": "out of memory" in str(exc).casefold(),
            },
        }
        arms["neural"] = failure
        arms["rule_neural_hybrid"] = {
            **failure,
            "reason_code": "blocked_by_neural_load_failure",
        }
        result = {
            "status": "failed",
            "same_frozen_records": True,
            "fallback_allowed": False,
            "arms": arms,
            "runtime": {
                "device": device,
                "model_path": Path(model_path).as_posix(),
            },
        }
        if return_predictions:
            result["_predictions"] = {"rule": rule_predictions}
        return result

    if torch is not None and device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    neural_predictions: dict[str, list[dict[str, Any]]] = {}
    hybrid_predictions: dict[str, list[dict[str, Any]]] = {}
    neural_latencies: list[float] = []
    hybrid_merge_latencies: list[float] = []
    try:
        for record in ordered:
            record_id = str(record["id"])
            text = str(record["text"])
            _synchronize(torch, device)
            started = time.perf_counter()
            neural_entities = neural.extract(text)
            _synchronize(torch, device)
            neural_latencies.append((time.perf_counter() - started) * 1000.0)
            validate_file_payload(
                neural_entities,
                raw_text=text,
                path=f"{record_id}.neural",
            )
            neural_predictions[record_id] = neural_entities

            merge_started = time.perf_counter()
            hybrid_entities = merge_rule_priority(
                text,
                rule_predictions[record_id],
                neural_entities,
                lab_entities=extract_lab_prepass_entities(text),
            )
            hybrid_merge_latencies.append(
                (time.perf_counter() - merge_started) * 1000.0
            )
            validate_file_payload(
                hybrid_entities,
                raw_text=text,
                path=f"{record_id}.rule_neural_hybrid",
            )
            hybrid_predictions[record_id] = hybrid_entities
    except Exception as exc:
        failure = {
            "status": "failed",
            "reason_code": "neural_execution_failed",
            "message": f"{type(exc).__name__}: {exc}",
            "metrics": None,
            "fallback_used": False,
            "substitute_used": False,
        }
        arms["neural"] = failure
        arms["rule_neural_hybrid"] = {
            **failure,
            "reason_code": "blocked_by_neural_failure",
        }
        result = {
            "status": "failed",
            "same_frozen_records": True,
            "fallback_allowed": False,
            "arms": arms,
            "runtime": {"device": device, "model_path": Path(model_path).as_posix()},
        }
        if return_predictions:
            result["_predictions"] = {"rule": rule_predictions}
        return result

    peak_vram = (
        int(torch.cuda.max_memory_allocated())
        if torch is not None and device.startswith("cuda")
        else 0
    )
    arms["neural"] = _completed_arm(
        ordered,
        neural_predictions,
        latencies_ms=neural_latencies,
        load_latency_ms=load_latency_ms,
        peak_vram_bytes=peak_vram,
        parameter_count=parameter_count,
    )
    arms["rule_neural_hybrid"] = _completed_arm(
        ordered,
        hybrid_predictions,
        # Hybrid quality reuses cached neural output. Report merge overhead and
        # expose neural latency separately instead of pretending it is free.
        latencies_ms=hybrid_merge_latencies,
        load_latency_ms=load_latency_ms,
        peak_vram_bytes=peak_vram,
        parameter_count=parameter_count,
        latency_scope="merge_only_over_cached_rule_and_neural_predictions",
    )
    result = {
        "status": "completed",
        "same_frozen_records": True,
        "fallback_allowed": False,
        "arms": arms,
        "runtime": {
            "device": device,
            "model_path": Path(model_path).as_posix(),
            "parameter_count": parameter_count,
            "local_files_only": True,
            "normal_inference_network_required": False,
            "neural_executions_per_document": 1,
        },
    }
    if return_predictions:
        result["_predictions"] = {
            "rule": rule_predictions,
            "neural": neural_predictions,
            "rule_neural_hybrid": hybrid_predictions,
        }
    return result


def _completed_arm(
    records: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    latencies_ms: Sequence[float],
    load_latency_ms: float,
    peak_vram_bytes: int,
    parameter_count: int,
    latency_scope: str = "strict_document_inference_model_load_excluded",
) -> dict[str, Any]:
    diagnostics = evaluate_extraction(records, predictions)
    gold_documents = {
        str(record["id"]): list(record.get("entities", [])) for record in records
    }
    official = score_documents(gold_documents, predictions).to_dict()
    total_ms = sum(latencies_ms)
    return {
        "status": "completed",
        "reason_code": None,
        "message": None,
        "fallback_used": False,
        "substitute_used": False,
        "metrics": {
            "official_score_simulator": official,
            "text_score": official["text_score"],
            "entity": diagnostics,
            "errors": _error_summary(records, predictions),
        },
        "runtime": {
            "load_latency_ms": load_latency_ms,
            "document_latency_p50_ms": (
                statistics.median(latencies_ms) if latencies_ms else 0.0
            ),
            "document_latency_p95_ms": _nearest_rank(latencies_ms, 0.95),
            "document_latency_max_ms": max(latencies_ms, default=0.0),
            "documents_per_second": (
                len(records) * 1000.0 / total_ms if total_ms else 0.0
            ),
            "peak_vram_bytes": peak_vram_bytes,
            "parameter_count": parameter_count,
            "latency_scope": latency_scope,
        },
        "predicted_entity_count": sum(len(rows) for rows in predictions.values()),
        "raw_offsets_validated": True,
    }


def _error_summary(
    records: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    false_positives: Counter[str] = Counter()
    false_negatives: Counter[str] = Counter()
    fp_examples: list[dict[str, Any]] = []
    fn_examples: list[dict[str, Any]] = []
    for record in records:
        record_id = str(record["id"])
        gold = {_entity_key(entity) for entity in record.get("entities", [])}
        predicted = {_entity_key(entity) for entity in predictions.get(record_id, [])}
        for start, end, entity_type in sorted(predicted - gold):
            false_positives[entity_type] += 1
            if len(fp_examples) < 20:
                fp_examples.append(
                    {"record_id": record_id, "position": [start, end], "type": entity_type}
                )
        for start, end, entity_type in sorted(gold - predicted):
            false_negatives[entity_type] += 1
            if len(fn_examples) < 20:
                fn_examples.append(
                    {"record_id": record_id, "position": [start, end], "type": entity_type}
                )
    return {
        "false_positives_by_type": dict(sorted(false_positives.items())),
        "false_negatives_by_type": dict(sorted(false_negatives.items())),
        "false_positive_examples": fp_examples,
        "false_negative_examples": fn_examples,
    }


def _validate_records(records: Sequence[Mapping[str, Any]]) -> None:
    if not records:
        raise ValueError("stress extraction evaluation requires at least one record")
    seen_ids: set[str] = set()
    for record in records:
        record_id = str(record.get("id", ""))
        if not record_id or record_id in seen_ids:
            raise ValueError(f"duplicate or empty stress record id: {record_id!r}")
        seen_ids.add(record_id)
        text = str(record.get("text", ""))
        validate_file_payload(
            list(record.get("entities", [])),
            raw_text=text,
            path=f"{record_id}.gold",
        )


def _neural_skip_reason(model_path: Path, device: str) -> tuple[str, str] | None:
    if not model_path.is_dir():
        return (
            "neural_checkpoint_missing",
            f"local neural checkpoint directory does not exist: {model_path}",
        )
    torch = _torch_module()
    if torch is None:
        return ("neural_dependency_missing", "PyTorch is not installed")
    if device.startswith("cuda") and not torch.cuda.is_available():
        return ("cuda_unavailable", f"requested neural device is unavailable: {device}")
    return None


def _skipped_arm(code: str, message: str) -> dict[str, Any]:
    return {
        "status": "skipped",
        "reason_code": code,
        "message": message,
        "metrics": None,
        "fallback_used": False,
        "substitute_used": False,
    }


def _parameter_count(neural: Any) -> int:
    model = getattr(neural, "_model", None)
    if model is None or not hasattr(model, "parameters"):
        return 0
    return sum(int(parameter.numel()) for parameter in model.parameters())


def _torch_module() -> Any | None:
    try:
        import torch
    except ImportError:
        return None
    return torch


def _synchronize(torch: Any | None, device: str) -> None:
    if torch is not None and device.startswith("cuda"):
        torch.cuda.synchronize()


def _nearest_rank(values: Sequence[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _entity_key(entity: Mapping[str, Any]) -> tuple[int, int, str]:
    start, end = entity["position"]
    return int(start), int(end), str(entity["type"])


__all__ = ["evaluate_extraction_stress"]
