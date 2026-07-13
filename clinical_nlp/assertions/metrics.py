"""Diagnostics for assertion prediction."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from clinical_nlp.evaluation.official_scorer import jaccard_similarity
from clinical_nlp.validation.official_schema import ASSERTION_LABELS


EntityKey = tuple[int, int, str]


def evaluate_assertions(
    gold_records: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Compute assertion Jaccard, per-label PRF, and scope-error examples."""

    label_counts = {
        label: Counter({"tp": 0, "fp": 0, "fn": 0}) for label in ASSERTION_LABELS
    }
    jaccard_scores: list[float] = []
    scope_errors: list[dict[str, Any]] = []
    missing_predictions = 0
    extra_predictions = 0

    for record in gold_records:
        record_id = str(record["id"])
        gold_entities = list(record.get("entities", []))
        predicted_entities = list(predicted_by_id.get(record_id, []))
        predicted_by_key = {_entity_key(entity): entity for entity in predicted_entities}
        gold_keys = {_entity_key(entity) for entity in gold_entities}

        for gold in gold_entities:
            predicted = predicted_by_key.get(_entity_key(gold))
            if predicted is None:
                missing_predictions += 1
                jaccard_scores.append(0.0)
                _add_label_counts(label_counts, gold.get("assertions", []), [])
                continue

            gold_assertions = list(gold.get("assertions", []))
            predicted_assertions = list(predicted.get("assertions", []))
            jaccard_scores.append(
                jaccard_similarity(gold_assertions, predicted_assertions)
            )
            _add_label_counts(label_counts, gold_assertions, predicted_assertions)

            if set(gold_assertions) != set(predicted_assertions):
                scope_errors.append(
                    {
                        "record_id": record_id,
                        "text": gold.get("text", ""),
                        "position": gold.get("position", []),
                        "type": gold.get("type", ""),
                        "gold_assertions": gold_assertions,
                        "predicted_assertions": predicted_assertions,
                    }
                )

        for predicted in predicted_entities:
            if _entity_key(predicted) in gold_keys:
                continue
            extra_predictions += 1
            _add_label_counts(label_counts, [], predicted.get("assertions", []))

    per_label = {
        label: _metrics_from_counts(label_counts[label]) for label in ASSERTION_LABELS
    }
    return {
        "assertions_score": _safe_average(jaccard_scores),
        "items": len(jaccard_scores),
        "per_label": per_label,
        "scope_errors": {
            "count": len(scope_errors),
            "examples": scope_errors[:10],
        },
        "missing_predictions": missing_predictions,
        "extra_predictions": extra_predictions,
    }


def _entity_key(entity: Mapping[str, Any]) -> EntityKey:
    start, end = entity["position"]
    return int(start), int(end), str(entity["type"])


def _add_label_counts(
    label_counts: Mapping[str, Counter[str]],
    gold_assertions: Sequence[str],
    predicted_assertions: Sequence[str],
) -> None:
    gold_set = set(gold_assertions)
    predicted_set = set(predicted_assertions)
    for label in ASSERTION_LABELS:
        if label in gold_set and label in predicted_set:
            label_counts[label]["tp"] += 1
        elif label in predicted_set:
            label_counts[label]["fp"] += 1
        elif label in gold_set:
            label_counts[label]["fn"] += 1


def _metrics_from_counts(counts: Counter[str]) -> dict[str, float | int]:
    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _f1(precision, recall)
    jaccard = _safe_div(tp, tp + fp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "jaccard": jaccard,
    }


def _safe_average(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 1.0


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
