"""Rule-based assertion prediction for extracted clinical entities."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from clinical_nlp.validation.official_schema import (
    ASSERTION_ELIGIBLE_TYPES,
    ASSERTION_LABELS,
    validate_file_payload,
)


NEGATED = ASSERTION_LABELS[0]
FAMILY = ASSERTION_LABELS[1]
HISTORICAL = ASSERTION_LABELS[2]


@dataclass(frozen=True)
class _CueGroup:
    label: str
    phrases: tuple[str, ...]


@dataclass(frozen=True)
class AssertionConfidenceDiagnostic:
    """Out-of-band rule confidence for one input entity.

    Diagnostics deliberately do not become fields on the official entity
    payload.  ``entity_index`` is the stable index in the caller-provided
    entity sequence and is also suitable as the compact per-document LLM id.
    """

    entity_index: int
    eligible: bool
    confidence: float
    reason: str
    assertions: tuple[str, ...]


@dataclass(frozen=True)
class RuleAssertionPrediction:
    """Rule output plus confidence diagnostics kept outside the payload."""

    entities: tuple[dict[str, Any], ...]
    diagnostics: tuple[AssertionConfidenceDiagnostic, ...]


_CUE_GROUPS = (
    _CueGroup(
        NEGATED,
        (
            "khong",
            "khong co",
            "khong ghi nhan",
            "khong thay",
            "khong con",
            "chua ghi nhan",
            "chua thay",
            "phu nhan",
            "am tinh voi",
        ),
    ),
    _CueGroup(
        FAMILY,
        (
            "me",
            "bo",
            "cha",
            "anh",
            "chi",
            "em",
            "con trai",
            "con gai",
            "con cua",
            "con benh nhan",
            "vo",
            "chong",
            "gia dinh",
            "nguoi nha",
            "than nhan",
            "tien su gia dinh",
        ),
    ),
    _CueGroup(
        HISTORICAL,
        (
            "tien su",
            "da tung",
            "truoc day",
            "truoc do",
            "da dieu tri",
            "da dung",
            "dang dung truoc",
        ),
    ),
)

_AMBIGUOUS_SCOPE_PHRASES = (
    "phan biet",
    "nghi",
    "chua loai tru",
    "co the",
    "theo doi",
)


class RuleBasedAssertionPredictor:
    """Predict assertion labels from local trigger windows before an entity."""

    def __init__(self, *, window_chars: int = 56):
        self.window_chars = window_chars

    def predict(
        self,
        text: str,
        entities: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return the unchanged US-006 official entity payload."""

        result = self.predict_with_diagnostics(text, entities)
        return [dict(entity) for entity in result.entities]

    def predict_with_diagnostics(
        self,
        text: str,
        entities: Sequence[Mapping[str, Any]],
    ) -> RuleAssertionPrediction:
        """Return predictions and explicit heuristic confidence diagnostics.

        These scores are intentionally conservative rule diagnostics, not
        calibrated probabilities.  US-016 owns final threshold calibration.
        """

        predicted: list[dict[str, Any]] = []
        diagnostics: list[AssertionConfidenceDiagnostic] = []
        for entity_index, entity in enumerate(entities):
            updated = dict(entity)
            if entity.get("type") in ASSERTION_ELIGIBLE_TYPES:
                labels, confidence, reason = self._labels_and_confidence_for(
                    text,
                    entity,
                )
                updated["assertions"] = labels
                eligible = True
            else:
                updated["assertions"] = []
                labels = []
                confidence = 1.0
                reason = "assertions_not_applicable"
                eligible = False
            predicted.append(updated)
            diagnostics.append(
                AssertionConfidenceDiagnostic(
                    entity_index=entity_index,
                    eligible=eligible,
                    confidence=confidence,
                    reason=reason,
                    assertions=tuple(labels),
                )
            )

        validate_file_payload(predicted, raw_text=text)
        return RuleAssertionPrediction(
            entities=tuple(predicted),
            diagnostics=tuple(diagnostics),
        )

    def _labels_for(self, text: str, entity: Mapping[str, Any]) -> list[str]:
        labels, _, _ = self._labels_and_confidence_for(text, entity)
        return labels

    def _labels_and_confidence_for(
        self,
        text: str,
        entity: Mapping[str, Any],
    ) -> tuple[list[str], float, str]:
        start = int(entity["position"][0])
        left_context = _fold_text(_left_scope(text, start, self.window_chars))

        labels = {
            cue_group.label
            for cue_group in _CUE_GROUPS
            if any(_contains_phrase(left_context, phrase) for phrase in cue_group.phrases)
        }
        ordered_labels = [label for label in ASSERTION_LABELS if label in labels]
        ambiguous = any(
            _contains_phrase(left_context, phrase)
            for phrase in _AMBIGUOUS_SCOPE_PHRASES
        )
        truncated = _left_scope_is_truncated(text, start, self.window_chars)

        if ambiguous and ordered_labels:
            return ordered_labels, 0.65, "matched_cue_with_ambiguous_scope"
        if ambiguous:
            return ordered_labels, 0.5, "ambiguous_scope_without_rule_cue"
        if truncated:
            return ordered_labels, 0.6, "left_scope_truncated"
        if ordered_labels:
            return ordered_labels, 1.0, "explicit_rule_cue"
        return ordered_labels, 0.9, "routine_scope_without_rule_cue"


def _left_scope(text: str, start: int, window_chars: int) -> str:
    prefix = text[max(0, start - window_chars) : start]
    parts = re.split(r"[.;\n\r]", prefix)
    return parts[-1] if parts else prefix


def _left_scope_is_truncated(text: str, start: int, window_chars: int) -> bool:
    if start <= window_chars:
        return False
    prefix = text[start - window_chars : start]
    return re.search(r"[.;\n\r]", prefix) is None


def _contains_phrase(text: str, phrase: str) -> bool:
    folded_phrase = _fold_text(phrase)
    escaped = re.escape(folded_phrase).replace(r"\ ", r"\s+")
    return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text) is not None


def _fold_text(text: str) -> str:
    folded = unicodedata.normalize("NFD", text.casefold())
    return "".join(
        _fold_char(char)
        for char in folded
        if unicodedata.category(char) != "Mn"
    )


def _fold_char(char: str) -> str:
    if char in {"\u0111", "\u0110"}:
        return "d"
    return char
