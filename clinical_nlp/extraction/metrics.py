"""Diagnostics for entity extraction and type classification."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from clinical_nlp.validation.official_schema import OFFICIAL_ENTITY_TYPES


HIGH_RISK_TYPE_PAIRS = (
    frozenset((OFFICIAL_ENTITY_TYPES[1], OFFICIAL_ENTITY_TYPES[2])),
    frozenset((OFFICIAL_ENTITY_TYPES[3], OFFICIAL_ENTITY_TYPES[0])),
)


def evaluate_extraction(
    gold_records: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Compute extraction/type diagnostics for records with gold entities."""

    per_type = {
        entity_type: {"tp": 0, "fp": 0, "fn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        for entity_type in OFFICIAL_ENTITY_TYPES
    }
    boundary_errors: list[dict[str, Any]] = []
    type_confusions: Counter[str] = Counter()
    high_risk_confusions: Counter[str] = Counter()
    exact_boundary_comparisons = 0
    high_risk_pair_opportunities: Counter[str] = Counter()
    high_risk_pair_confusions: Counter[str] = Counter()
    false_positive_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    total_tp = total_fp = total_fn = 0
    for record in gold_records:
        record_id = str(record["id"])
        gold_entities = list(record.get("entities", []))
        predicted_entities = list(predicted_by_id.get(record_id, []))

        gold_exact = _entity_keys(gold_entities)
        predicted_exact = _entity_keys(predicted_entities)
        true_positive_keys = gold_exact & predicted_exact
        false_positive_keys = predicted_exact - gold_exact
        false_negative_keys = gold_exact - predicted_exact

        total_tp += len(true_positive_keys)
        total_fp += len(false_positive_keys)
        total_fn += len(false_negative_keys)

        for _, _, entity_type in true_positive_keys:
            per_type[entity_type]["tp"] += 1
        for start, end, entity_type in false_positive_keys:
            per_type[entity_type]["fp"] += 1
            if len(false_positive_examples[entity_type]) < 5:
                false_positive_examples[entity_type].append(
                    {"record_id": record_id, "position": [start, end]}
                )
        for _, _, entity_type in false_negative_keys:
            per_type[entity_type]["fn"] += 1

        comparison_count, pair_opportunities, pair_confusions = _collect_type_confusions(
            record_id,
            gold_entities,
            predicted_entities,
            type_confusions,
            high_risk_confusions,
        )
        exact_boundary_comparisons += comparison_count
        high_risk_pair_opportunities.update(pair_opportunities)
        high_risk_pair_confusions.update(pair_confusions)
        boundary_errors.extend(
            _boundary_errors(record_id, gold_entities, predicted_entities)
        )

    for metrics in per_type.values():
        metrics["precision"] = _safe_div(metrics["tp"], metrics["tp"] + metrics["fp"])
        metrics["recall"] = _safe_div(metrics["tp"], metrics["tp"] + metrics["fn"])
        metrics["f1"] = _f1(metrics["precision"], metrics["recall"])
        metrics["false_positive_rate"] = _safe_div(metrics["fp"], metrics["tp"] + metrics["fp"])

    micro_precision = _safe_div(total_tp, total_tp + total_fp)
    micro_recall = _safe_div(total_tp, total_tp + total_fn)
    micro_f1 = _f1(micro_precision, micro_recall)
    macro_f1 = sum(metrics["f1"] for metrics in per_type.values()) / len(per_type)

    return {
        "micro": {
            "precision": micro_precision,
            "recall": micro_recall,
            "f1": micro_f1,
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
        },
        "macro_f1": macro_f1,
        "per_type": per_type,
        "boundary_errors": {
            "count": len(boundary_errors),
            "examples": boundary_errors[:10],
        },
        "type_confusions": dict(sorted(type_confusions.items())),
        "type_confusion_rate": {
            "confusions": sum(type_confusions.values()),
            "exact_boundary_comparisons": exact_boundary_comparisons,
            "rate": _safe_div(
                sum(type_confusions.values()),
                exact_boundary_comparisons,
            ),
        },
        "high_risk_type_confusions": dict(sorted(high_risk_confusions.items())),
        "high_risk_type_confusion_rates": {
            pair_name: {
                "confusions": high_risk_pair_confusions[pair_name],
                "opportunities": high_risk_pair_opportunities[pair_name],
                "rate": _safe_div(
                    high_risk_pair_confusions[pair_name],
                    high_risk_pair_opportunities[pair_name],
                ),
            }
            for pair_name in sorted(_high_risk_pair_names())
        },
        "false_positive_examples": dict(false_positive_examples),
        "safety_floor": {
            "metric": "macro_f1",
            "threshold": 0.4,
            "passed": macro_f1 >= 0.4,
        },
    }


def evaluate_exact_component(
    gold_records: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    entity_types: tuple[str, ...],
) -> dict[str, Any]:
    """Evaluate exact span/type matches for a focused component."""

    target_types = set(entity_types)
    total_tp = total_fp = total_fn = 0
    per_type = {
        entity_type: {"tp": 0, "fp": 0, "fn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        for entity_type in entity_types
    }

    for record in gold_records:
        record_id = str(record["id"])
        gold_keys = {
            key
            for key in _entity_keys(record.get("entities", []))
            if key[2] in target_types
        }
        predicted_keys = {
            key
            for key in _entity_keys(predicted_by_id.get(record_id, []))
            if key[2] in target_types
        }

        true_positive_keys = gold_keys & predicted_keys
        false_positive_keys = predicted_keys - gold_keys
        false_negative_keys = gold_keys - predicted_keys

        total_tp += len(true_positive_keys)
        total_fp += len(false_positive_keys)
        total_fn += len(false_negative_keys)

        for _, _, entity_type in true_positive_keys:
            per_type[entity_type]["tp"] += 1
        for _, _, entity_type in false_positive_keys:
            per_type[entity_type]["fp"] += 1
        for _, _, entity_type in false_negative_keys:
            per_type[entity_type]["fn"] += 1

    for metrics in per_type.values():
        metrics["precision"] = _safe_div(metrics["tp"], metrics["tp"] + metrics["fp"])
        metrics["recall"] = _safe_div(metrics["tp"], metrics["tp"] + metrics["fn"])
        metrics["f1"] = _f1(metrics["precision"], metrics["recall"])

    precision = _safe_div(total_tp, total_tp + total_fp)
    recall = _safe_div(total_tp, total_tp + total_fn)
    return {
        "entity_types": list(entity_types),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "per_type": per_type,
    }


def load_gold_records(
    root: str | Path = "data/training",
    *,
    splits: tuple[str, ...] = ("seed", "dev"),
) -> list[Mapping[str, Any]]:
    root_path = Path(root)
    manifest = _read_json(root_path / "manifest.json")
    records: list[Mapping[str, Any]] = []
    for split in splits:
        split_info = manifest.get("splits", {}).get(split, {})
        split_path = root_path / split_info.get("path", "")
        records.extend(_read_jsonl(split_path))
    return records


def _collect_type_confusions(
    record_id: str,
    gold_entities: Sequence[Mapping[str, Any]],
    predicted_entities: Sequence[Mapping[str, Any]],
    type_confusions: Counter[str],
    high_risk_confusions: Counter[str],
) -> tuple[int, Counter[str], Counter[str]]:
    exact_boundary_comparisons = 0
    pair_opportunities: Counter[str] = Counter()
    pair_confusions: Counter[str] = Counter()
    for gold in gold_entities:
        gold_start, gold_end = gold["position"]
        for predicted in predicted_entities:
            pred_start, pred_end = predicted["position"]
            if [gold_start, gold_end] != [pred_start, pred_end]:
                continue
            exact_boundary_comparisons += 1
            pair = next(
                (
                    risk_pair
                    for risk_pair in HIGH_RISK_TYPE_PAIRS
                    if gold["type"] in risk_pair and predicted["type"] in risk_pair
                ),
                None,
            )
            if pair is not None:
                pair_name = _high_risk_pair_name(pair)
                pair_opportunities[pair_name] += 1
            if gold["type"] == predicted["type"]:
                continue
            key = f"{gold['type']} -> {predicted['type']}"
            type_confusions[key] += 1
            if pair is not None:
                high_risk_confusions[key] += 1
                pair_confusions[pair_name] += 1
    return exact_boundary_comparisons, pair_opportunities, pair_confusions


def _high_risk_pair_names() -> tuple[str, ...]:
    return tuple(_high_risk_pair_name(pair) for pair in HIGH_RISK_TYPE_PAIRS)


def _high_risk_pair_name(pair: frozenset[str]) -> str:
    ordered = [entity_type for entity_type in OFFICIAL_ENTITY_TYPES if entity_type in pair]
    return " <-> ".join(ordered)


def _boundary_errors(
    record_id: str,
    gold_entities: Sequence[Mapping[str, Any]],
    predicted_entities: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    for gold in gold_entities:
        gold_start, gold_end = gold["position"]
        for predicted in predicted_entities:
            pred_start, pred_end = predicted["position"]
            if gold["type"] != predicted["type"]:
                continue
            if [gold_start, gold_end] == [pred_start, pred_end]:
                continue
            if gold_start < pred_end and pred_start < gold_end:
                errors.append(
                    {
                        "record_id": record_id,
                        "type": gold["type"],
                        "gold": gold["position"],
                        "predicted": predicted["position"],
                    }
                )
    return errors


def _entity_keys(entities: Sequence[Mapping[str, Any]]) -> set[tuple[int, int, str]]:
    return {
        (int(entity["position"][0]), int(entity["position"][1]), str(entity["type"]))
        for entity in entities
    }


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _read_json(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, Mapping):
        return {}
    return data


def _read_jsonl(path: Path) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if isinstance(record, Mapping):
                records.append(record)
    return records
