"""Official-score simulator for Clinical NLP Round 1 outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from clinical_nlp.validation.official_schema import (
    OFFICIAL_ENTITY_TYPES,
    validate_file_payload,
)


FINAL_WEIGHTS = {
    "text_score": 0.3,
    "assertions_score": 0.3,
    "candidates_score": 0.4,
}

Entity = Mapping[str, Any]
DocumentEntities = Mapping[str, Sequence[Entity]]


@dataclass
class _ScoreAccumulator:
    text_sum: float = 0.0
    assertions_sum: float = 0.0
    candidates_weighted_sum: float = 0.0
    candidates_weight: float = 0.0
    item_count: int = 0
    matched: int = 0
    missed: int = 0
    extra: int = 0
    type_confusions: int = 0

    def add_pair(
        self,
        *,
        text_score: float,
        assertions_score: float,
        candidates_score: float,
        candidates_weight: float,
    ) -> None:
        self.text_sum += text_score
        self.assertions_sum += assertions_score
        self.candidates_weighted_sum += candidates_score * candidates_weight
        self.candidates_weight += candidates_weight
        self.item_count += 1
        self.matched += 1

    def add_missed(self, *, candidates_weight: float) -> None:
        self.candidates_weight += candidates_weight
        self.item_count += 1
        self.missed += 1

    def add_extra(self, *, candidates_weight: float = 1.0) -> None:
        self.candidates_weight += candidates_weight
        self.item_count += 1
        self.extra += 1

    def as_dict(self) -> dict[str, float | int]:
        text_score = _safe_average(self.text_sum, self.item_count)
        assertions_score = _safe_average(self.assertions_sum, self.item_count)
        candidates_score = _safe_average(
            self.candidates_weighted_sum,
            self.candidates_weight,
        )
        final_score = (
            FINAL_WEIGHTS["text_score"] * text_score
            + FINAL_WEIGHTS["assertions_score"] * assertions_score
            + FINAL_WEIGHTS["candidates_score"] * candidates_score
        )
        return {
            "text_score": text_score,
            "assertions_score": assertions_score,
            "candidates_score": candidates_score,
            "final_score": final_score,
            "items": self.item_count,
            "matched": self.matched,
            "missed": self.missed,
            "extra": self.extra,
            "type_confusions": self.type_confusions,
            "candidate_weight": self.candidates_weight,
        }


@dataclass
class ScoreResult:
    """Structured scorer output with overall, per-type, and module views."""

    overall: _ScoreAccumulator
    per_type: dict[str, _ScoreAccumulator]
    documents: dict[str, dict[str, float | int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        overall = self.overall.as_dict()
        return {
            **overall,
            "weights": dict(FINAL_WEIGHTS),
            "per_type": {
                entity_type: accumulator.as_dict()
                for entity_type, accumulator in self.per_type.items()
            },
            "modules": {
                "text": {
                    "score": overall["text_score"],
                    "items": overall["items"],
                },
                "assertions": {
                    "score": overall["assertions_score"],
                    "items": overall["items"],
                },
                "candidates": {
                    "score": overall["candidates_score"],
                    "weight": overall["candidate_weight"],
                },
            },
            "documents": self.documents,
        }


def score_documents(
    gold_documents: DocumentEntities,
    predicted_documents: DocumentEntities,
) -> ScoreResult:
    """Score multiple document payloads keyed by document id."""

    result = ScoreResult(
        overall=_ScoreAccumulator(),
        per_type={entity_type: _ScoreAccumulator() for entity_type in OFFICIAL_ENTITY_TYPES},
    )

    for document_id in sorted(set(gold_documents) | set(predicted_documents)):
        document_result = score_entities(
            gold_documents.get(document_id, []),
            predicted_documents.get(document_id, []),
        )
        _merge_accumulators(result.overall, document_result.overall)
        for entity_type, accumulator in document_result.per_type.items():
            _merge_accumulators(result.per_type[entity_type], accumulator)
        result.documents[document_id] = document_result.overall.as_dict()

    return result


def score_entities(
    gold_entities: Sequence[Entity],
    predicted_entities: Sequence[Entity],
) -> ScoreResult:
    """Score one document's gold and predicted entity lists."""

    validate_file_payload(list(gold_entities), path="gold")
    validate_file_payload(list(predicted_entities), path="predicted")

    result = ScoreResult(
        overall=_ScoreAccumulator(),
        per_type={entity_type: _ScoreAccumulator() for entity_type in OFFICIAL_ENTITY_TYPES},
    )
    matched_gold: set[int] = set()
    matched_predicted: set[int] = set()

    for gold_index, predicted_index, text_score in _best_same_type_pairs(
        gold_entities,
        predicted_entities,
    ):
        gold = gold_entities[gold_index]
        predicted = predicted_entities[predicted_index]
        entity_type = gold["type"]
        assertions_score = jaccard_similarity(
            gold["assertions"],
            predicted["assertions"],
        )
        candidates_score = jaccard_similarity(
            gold["candidates"],
            predicted["candidates"],
        )
        candidate_weight = _candidate_weight(gold["candidates"])
        _add_pair_to(
            result,
            entity_type=entity_type,
            text_score=text_score,
            assertions_score=assertions_score,
            candidates_score=candidates_score,
            candidates_weight=candidate_weight,
        )
        matched_gold.add(gold_index)
        matched_predicted.add(predicted_index)

    for gold_index, gold in enumerate(gold_entities):
        if gold_index in matched_gold:
            continue
        _add_missed_to(
            result,
            entity_type=gold["type"],
            candidates_weight=_candidate_weight(gold["candidates"]),
        )

    for predicted_index, predicted in enumerate(predicted_entities):
        if predicted_index in matched_predicted:
            continue
        _add_extra_to(
            result,
            entity_type=predicted["type"],
            candidates_weight=max(1, len(predicted["candidates"])),
        )

    _count_type_confusions(result, gold_entities, predicted_entities)
    return result


def word_error_similarity(gold_text: str, predicted_text: str) -> float:
    """Return WER-style similarity in [0, 1] over whitespace tokens."""

    gold_tokens = gold_text.split()
    predicted_tokens = predicted_text.split()
    if not gold_tokens:
        return 1.0 if not predicted_tokens else 0.0

    distance = _edit_distance(gold_tokens, predicted_tokens)
    return max(0.0, 1.0 - (distance / len(gold_tokens)))


def jaccard_similarity(gold_values: Sequence[str], predicted_values: Sequence[str]) -> float:
    """Return Jaccard similarity with empty-empty treated as a perfect match."""

    gold_set = set(gold_values)
    predicted_set = set(predicted_values)
    if not gold_set and not predicted_set:
        return 1.0
    return len(gold_set & predicted_set) / len(gold_set | predicted_set)


def _best_same_type_pairs(
    gold_entities: Sequence[Entity],
    predicted_entities: Sequence[Entity],
) -> list[tuple[int, int, float]]:
    candidates: list[tuple[float, int, int]] = []
    for gold_index, gold in enumerate(gold_entities):
        for predicted_index, predicted in enumerate(predicted_entities):
            if gold["type"] != predicted["type"]:
                continue
            text_score = word_error_similarity(gold["text"], predicted["text"])
            if text_score <= 0:
                continue
            candidates.append((text_score, gold_index, predicted_index))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    pairs: list[tuple[int, int, float]] = []
    used_gold: set[int] = set()
    used_predicted: set[int] = set()
    for text_score, gold_index, predicted_index in candidates:
        if gold_index in used_gold or predicted_index in used_predicted:
            continue
        used_gold.add(gold_index)
        used_predicted.add(predicted_index)
        pairs.append((gold_index, predicted_index, text_score))
    return pairs


def _count_type_confusions(
    result: ScoreResult,
    gold_entities: Sequence[Entity],
    predicted_entities: Sequence[Entity],
) -> None:
    for gold in gold_entities:
        for predicted in predicted_entities:
            if gold["text"] == predicted["text"] and gold["type"] != predicted["type"]:
                result.overall.type_confusions += 1
                result.per_type[gold["type"]].type_confusions += 1


def _candidate_weight(candidates: Sequence[str]) -> int:
    return max(1, len(candidates))


def _add_pair_to(
    result: ScoreResult,
    *,
    entity_type: str,
    text_score: float,
    assertions_score: float,
    candidates_score: float,
    candidates_weight: float,
) -> None:
    result.overall.add_pair(
        text_score=text_score,
        assertions_score=assertions_score,
        candidates_score=candidates_score,
        candidates_weight=candidates_weight,
    )
    result.per_type[entity_type].add_pair(
        text_score=text_score,
        assertions_score=assertions_score,
        candidates_score=candidates_score,
        candidates_weight=candidates_weight,
    )


def _add_missed_to(
    result: ScoreResult,
    *,
    entity_type: str,
    candidates_weight: float,
) -> None:
    result.overall.add_missed(candidates_weight=candidates_weight)
    result.per_type[entity_type].add_missed(candidates_weight=candidates_weight)


def _add_extra_to(
    result: ScoreResult,
    *,
    entity_type: str,
    candidates_weight: float,
) -> None:
    result.overall.add_extra(candidates_weight=candidates_weight)
    result.per_type[entity_type].add_extra(candidates_weight=candidates_weight)


def _merge_accumulators(target: _ScoreAccumulator, source: _ScoreAccumulator) -> None:
    target.text_sum += source.text_sum
    target.assertions_sum += source.assertions_sum
    target.candidates_weighted_sum += source.candidates_weighted_sum
    target.candidates_weight += source.candidates_weight
    target.item_count += source.item_count
    target.matched += source.matched
    target.missed += source.missed
    target.extra += source.extra
    target.type_confusions += source.type_confusions


def _safe_average(total: float, denominator: float) -> float:
    if denominator == 0:
        return 1.0
    return total / denominator


def _edit_distance(left: Sequence[str], right: Sequence[str]) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_value in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_value in enumerate(right, start=1):
            substitution_cost = 0 if left_value == right_value else 1
            current.append(
                min(
                    previous[right_index] + 1,
                    current[right_index - 1] + 1,
                    previous[right_index - 1] + substitution_cost,
                )
            )
        previous = current
    return previous[-1]
