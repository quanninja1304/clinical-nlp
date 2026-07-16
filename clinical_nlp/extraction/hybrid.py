"""Deterministic neural/rule hybrid extraction and explicit fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from clinical_nlp.extraction.neural import (
    DEFAULT_NEURAL_MODEL_PATH,
    NeuralEntityExtractor,
    build_neural_extractor,
)
from clinical_nlp.extraction.rule_based import (
    RuleBasedEntityExtractor,
    build_default_extractor,
    extract_lab_prepass_entities,
)
from clinical_nlp.validation.official_schema import (
    OFFICIAL_ENTITY_TYPES,
    validate_file_payload,
)


class EntityExtractor(Protocol):
    def extract(self, text: str) -> list[dict[str, Any]]:
        """Return schema-shaped entities for one raw note."""


LabExtractor = Callable[[str], list[dict[str, Any]]]


class FallbackEntityExtractor:
    """Use a named fallback only when the primary extractor raises."""

    def __init__(self, primary: EntityExtractor, fallback: EntityExtractor):
        self.primary = primary
        self.fallback = fallback
        self.last_fallback_error: Exception | None = None

    def extract(self, text: str) -> list[dict[str, Any]]:
        self.last_fallback_error = None
        try:
            entities = self.primary.extract(text)
        except Exception as exc:  # noqa: BLE001 - explicit runtime fallback contract.
            self.last_fallback_error = exc
            entities = self.fallback.extract(text)
        validate_file_payload(entities, raw_text=text)
        return entities


class HybridEntityExtractor:
    """Combine rule/lab signals with neural spans using rule-first priority."""

    def __init__(
        self,
        neural_extractor: EntityExtractor,
        rule_extractor: EntityExtractor,
        *,
        lab_extractor: LabExtractor = extract_lab_prepass_entities,
        fallback_on_neural_error: bool = True,
    ):
        self.neural_extractor = neural_extractor
        self.rule_extractor = rule_extractor
        self.lab_extractor = lab_extractor
        self.fallback_on_neural_error = fallback_on_neural_error
        self.last_fallback_error: Exception | None = None

    def extract(self, text: str) -> list[dict[str, Any]]:
        rule_entities = self.rule_extractor.extract(text)
        lab_entities = self.lab_extractor(text)
        self.last_fallback_error = None
        try:
            neural_entities = self.neural_extractor.extract(text)
        except Exception as exc:  # noqa: BLE001 - controlled and observable fallback.
            if not self.fallback_on_neural_error:
                raise
            self.last_fallback_error = exc
            neural_entities = []

        return merge_rule_priority(
            text,
            rule_entities,
            neural_entities,
            lab_entities=lab_entities,
        )


def merge_rule_priority(
    text: str,
    rule_entities: Sequence[dict[str, Any]],
    neural_entities: Sequence[dict[str, Any]],
    *,
    lab_entities: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Merge sources in full-rule, lab-prepass, then neural priority order."""

    validate_file_payload(list(rule_entities), raw_text=text, path="rule")
    validate_file_payload(list(lab_entities), raw_text=text, path="lab_prepass")
    validate_file_payload(list(neural_entities), raw_text=text, path="neural")

    type_priority = {entity_type: index for index, entity_type in enumerate(OFFICIAL_ENTITY_TYPES)}
    selected: list[dict[str, Any]] = []
    exact_keys: set[tuple[int, int, str]] = set()

    for source in (rule_entities, lab_entities, neural_entities):
        ordered = sorted(
            source,
            key=lambda entity: (
                int(entity["position"][0]),
                int(entity["position"][1]),
                type_priority[str(entity["type"])],
            ),
        )
        for entity in ordered:
            start, end = (int(value) for value in entity["position"])
            key = (start, end, str(entity["type"]))
            if key in exact_keys:
                continue
            if any(_entities_overlap(entity, existing) for existing in selected):
                continue
            selected.append(dict(entity))
            exact_keys.add(key)

    selected.sort(
        key=lambda entity: (
            int(entity["position"][0]),
            int(entity["position"][1]),
            type_priority[str(entity["type"])],
        )
    )
    validate_file_payload(selected, raw_text=text)
    return selected


def build_hybrid_extractor(
    model_path: str | Path = DEFAULT_NEURAL_MODEL_PATH,
    *,
    training_root: str | Path = "data/training",
    terminology_root: str | Path = "data/terminology/minimal",
    device: str | None = None,
    max_length: int = 512,
    stride: int = 128,
    batch_size: int = 8,
    confidence_threshold: float = 0.0,
    confidence_thresholds: Mapping[str, float] | None = None,
    fallback_on_neural_error: bool = True,
) -> HybridEntityExtractor:
    """Build the local rule/neural hybrid with an observable rule fallback."""

    neural: NeuralEntityExtractor = build_neural_extractor(
        model_path,
        device=device,
        max_length=max_length,
        stride=stride,
        batch_size=batch_size,
        confidence_threshold=confidence_threshold,
        confidence_thresholds=confidence_thresholds,
    )
    rule: RuleBasedEntityExtractor = build_default_extractor(
        training_root=training_root,
        terminology_root=terminology_root,
    )
    return HybridEntityExtractor(
        neural,
        rule,
        fallback_on_neural_error=fallback_on_neural_error,
    )


def _entities_overlap(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_start, left_end = (int(value) for value in left["position"])
    right_start, right_end = (int(value) for value in right["position"])
    return left_start < right_end and right_start < left_end
