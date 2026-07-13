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


class RuleBasedAssertionPredictor:
    """Predict assertion labels from local trigger windows before an entity."""

    def __init__(self, *, window_chars: int = 56):
        self.window_chars = window_chars

    def predict(
        self,
        text: str,
        entities: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        predicted: list[dict[str, Any]] = []
        for entity in entities:
            updated = dict(entity)
            if entity.get("type") in ASSERTION_ELIGIBLE_TYPES:
                updated["assertions"] = self._labels_for(text, entity)
            else:
                updated["assertions"] = []
            predicted.append(updated)

        validate_file_payload(predicted, raw_text=text)
        return predicted

    def _labels_for(self, text: str, entity: Mapping[str, Any]) -> list[str]:
        start = int(entity["position"][0])
        left_context = _fold_text(_left_scope(text, start, self.window_chars))

        labels = {
            cue_group.label
            for cue_group in _CUE_GROUPS
            if any(_contains_phrase(left_context, phrase) for phrase in cue_group.phrases)
        }
        return [label for label in ASSERTION_LABELS if label in labels]


def _left_scope(text: str, start: int, window_chars: int) -> str:
    prefix = text[max(0, start - window_chars) : start]
    parts = re.split(r"[.;\n\r]", prefix)
    return parts[-1] if parts else prefix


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
