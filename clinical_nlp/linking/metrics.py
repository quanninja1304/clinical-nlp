"""Diagnostics for ICD-10/RxNorm candidate-set linking."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from clinical_nlp.evaluation.official_scorer import jaccard_similarity
from clinical_nlp.linking.candidate_set import DIAGNOSIS, MEDICATION
from clinical_nlp.terminology import ICD10, RXNORM


EntityKey = tuple[int, int, str]


TYPE_TO_TERMINOLOGY = {
    DIAGNOSIS: ICD10,
    MEDICATION: RXNORM,
}


def evaluate_candidate_linking(
    gold_records: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    retrieval_pools_by_id: Mapping[str, Mapping[EntityKey, Sequence[str]]] | None = None,
) -> dict[str, Any]:
    """Measure final candidate Jaccard and retrieval-pool recall."""

    pools_by_id = retrieval_pools_by_id or {}
    per_terminology = {
        terminology: _empty_metrics() for terminology in (ICD10, RXNORM)
    }
    overall_scores: list[float] = []
    mismatches: list[dict[str, Any]] = []
    missing_predictions = 0
    extra_predictions = 0

    for record in gold_records:
        record_id = str(record["id"])
        gold_entities = [
            entity
            for entity in record.get("entities", [])
            if entity.get("type") in TYPE_TO_TERMINOLOGY
        ]
        predicted_entities = [
            entity
            for entity in predicted_by_id.get(record_id, [])
            if entity.get("type") in TYPE_TO_TERMINOLOGY
        ]
        predicted_by_key = {_entity_key(entity): entity for entity in predicted_entities}
        gold_keys = {_entity_key(entity) for entity in gold_entities}
        retrieval_pools = pools_by_id.get(record_id, {})

        for gold in gold_entities:
            key = _entity_key(gold)
            terminology = TYPE_TO_TERMINOLOGY[str(gold["type"])]
            metrics = per_terminology[terminology]
            predicted = predicted_by_key.get(key)
            if predicted is None:
                missing_predictions += 1
                predicted_candidates: list[str] = []
            else:
                predicted_candidates = list(predicted.get("candidates", []))

            gold_candidates = list(gold.get("candidates", []))
            pool_candidates = list(retrieval_pools.get(key, ()))
            score = jaccard_similarity(gold_candidates, predicted_candidates)
            overall_scores.append(score)
            _update_metrics(metrics, gold_candidates, predicted_candidates, pool_candidates, score)

            if set(gold_candidates) != set(predicted_candidates):
                mismatches.append(
                    {
                        "record_id": record_id,
                        "text": gold.get("text", ""),
                        "position": gold.get("position", []),
                        "type": gold.get("type", ""),
                        "gold_candidates": gold_candidates,
                        "predicted_candidates": predicted_candidates,
                        "retrieval_pool": pool_candidates,
                    }
                )

        for predicted in predicted_entities:
            if _entity_key(predicted) not in gold_keys:
                extra_predictions += 1

    return {
        "candidate_set_jaccard": _safe_average(overall_scores),
        "items": len(overall_scores),
        "retrieval_pool_recall": _aggregate_retrieval_recall(per_terminology),
        "per_terminology": {
            terminology: _finalize_metrics(metrics)
            for terminology, metrics in per_terminology.items()
        },
        "candidate_set_size": _aggregate_size_counts(per_terminology),
        "mismatches": {
            "count": len(mismatches),
            "examples": mismatches[:10],
        },
        "missing_predictions": missing_predictions,
        "extra_predictions": extra_predictions,
    }


def _empty_metrics() -> dict[str, Any]:
    return {
        "items": 0,
        "jaccard_sum": 0.0,
        "gold_code_count": 0,
        "retrieved_gold_code_count": 0,
        "final_gold_code_count": 0,
        "candidate_set_size": Counter(),
    }


def _update_metrics(
    metrics: dict[str, Any],
    gold_candidates: Sequence[str],
    predicted_candidates: Sequence[str],
    pool_candidates: Sequence[str],
    score: float,
) -> None:
    gold_set = set(gold_candidates)
    predicted_set = set(predicted_candidates)
    pool_set = set(pool_candidates)

    metrics["items"] += 1
    metrics["jaccard_sum"] += score
    metrics["gold_code_count"] += len(gold_set)
    metrics["retrieved_gold_code_count"] += len(gold_set & pool_set)
    metrics["final_gold_code_count"] += len(gold_set & predicted_set)
    metrics["candidate_set_size"][len(predicted_set)] += 1


def _finalize_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    items = int(metrics["items"])
    gold_code_count = int(metrics["gold_code_count"])
    return {
        "items": items,
        "candidate_set_jaccard": (
            float(metrics["jaccard_sum"]) / items if items else 1.0
        ),
        "retrieval_pool_recall": _safe_div(
            float(metrics["retrieved_gold_code_count"]),
            gold_code_count,
        ),
        "final_gold_recall": _safe_div(
            float(metrics["final_gold_code_count"]),
            gold_code_count,
        ),
        "gold_code_count": gold_code_count,
        "candidate_set_size": {
            str(size): count
            for size, count in sorted(metrics["candidate_set_size"].items())
        },
    }


def _aggregate_retrieval_recall(per_terminology: Mapping[str, Mapping[str, Any]]) -> float:
    retrieved = sum(
        float(metrics["retrieved_gold_code_count"])
        for metrics in per_terminology.values()
    )
    total = sum(float(metrics["gold_code_count"]) for metrics in per_terminology.values())
    return _safe_div(retrieved, total)


def _aggregate_size_counts(per_terminology: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    counts: Counter[int] = Counter()
    for metrics in per_terminology.values():
        counts.update(metrics["candidate_set_size"])
    return {str(size): count for size, count in sorted(counts.items())}


def _entity_key(entity: Mapping[str, Any]) -> EntityKey:
    start, end = entity["position"]
    return int(start), int(end), str(entity["type"])


def _safe_average(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 1.0


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 1.0
