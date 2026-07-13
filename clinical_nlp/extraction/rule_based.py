"""Conservative rule-based entity extraction baseline."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from clinical_nlp.terminology import build_default_terminology_indexes
from clinical_nlp.validation.official_schema import OFFICIAL_ENTITY_TYPES, validate_file_payload


SYMPTOM = OFFICIAL_ENTITY_TYPES[0]
LAB_NAME = OFFICIAL_ENTITY_TYPES[1]
LAB_RESULT = OFFICIAL_ENTITY_TYPES[2]
DIAGNOSIS = OFFICIAL_ENTITY_TYPES[3]
MEDICATION = OFFICIAL_ENTITY_TYPES[4]


TYPE_PRIORITY = {
    LAB_NAME: 0,
    LAB_RESULT: 0,
    DIAGNOSIS: 1,
    MEDICATION: 2,
    SYMPTOM: 3,
}


@dataclass(frozen=True)
class LexiconEntry:
    text: str
    entity_type: str
    source: str


@dataclass(frozen=True)
class SectionCue:
    start: int
    end: int
    text: str
    label: str


@dataclass(frozen=True)
class _SpanCandidate:
    start: int
    end: int
    entity_type: str
    source: str

    @property
    def text_length(self) -> int:
        return self.end - self.start


class RuleBasedEntityExtractor:
    """Small deterministic baseline for US-005 diagnostics."""

    def __init__(self, lexicon_entries: Iterable[LexiconEntry]):
        entries_by_type_then_text: dict[tuple[str, str], LexiconEntry] = {}
        for entry in lexicon_entries:
            if entry.entity_type not in OFFICIAL_ENTITY_TYPES:
                continue
            normalized = _fold_text(entry.text).strip()
            if not normalized:
                continue
            key = (entry.entity_type, normalized)
            entries_by_type_then_text[key] = entry

        self._entries = tuple(
            sorted(
                entries_by_type_then_text.values(),
                key=lambda entry: (
                    TYPE_PRIORITY[entry.entity_type],
                    -len(entry.text),
                    entry.text.casefold(),
                ),
            )
        )

    def extract(self, text: str) -> list[dict[str, Any]]:
        section_cues = detect_section_cues(text)
        candidates: list[_SpanCandidate] = []
        candidates.extend(_extract_lab_candidates(text))
        candidates.extend(self._extract_lexicon_candidates(text, section_cues))
        candidates.extend(_combine_adjacent_diagnosis_candidates(text, candidates))

        entities = [
            _to_entity(text, candidate)
            for candidate in _select_non_overlapping(candidates)
        ]
        validate_file_payload(entities, raw_text=text)
        return entities

    def _extract_lexicon_candidates(
        self,
        text: str,
        section_cues: Sequence[SectionCue],
    ) -> list[_SpanCandidate]:
        folded_text = _fold_text(text)
        candidates: list[_SpanCandidate] = []
        for entry in self._entries:
            folded_phrase = _fold_text(entry.text).strip()
            for match in _find_phrase(folded_text, folded_phrase):
                entity_type = _contextual_type(
                    text,
                    match.start(),
                    match.end(),
                    entry.entity_type,
                    section_cues,
                )
                candidates.append(
                    _SpanCandidate(
                        start=match.start(),
                        end=match.end(),
                        entity_type=entity_type,
                        source=entry.source,
                    )
                )
        return candidates


def build_default_extractor(
    *,
    training_root: str | Path = "data/training",
    terminology_root: str | Path = "data/terminology/minimal",
) -> RuleBasedEntityExtractor:
    """Build a local baseline from seed/silver phrases and terminology tables."""

    entries = list(_terminology_entries(terminology_root))
    entries.extend(_training_phrase_entries(training_root, splits=("seed", "silver")))
    entries.extend(
        [
            LexiconEntry("glucose mau", LAB_NAME, "built_in_lab_pattern"),
            LexiconEntry("glucose", LAB_NAME, "built_in_lab_pattern"),
        ]
    )
    return RuleBasedEntityExtractor(entries)


def extract_lab_prepass_entities(text: str) -> list[dict[str, Any]]:
    """Run only the lab-pair pre-pass and return schema-shaped entities."""

    entities = [
        _to_entity(text, candidate)
        for candidate in _select_non_overlapping(_extract_lab_candidates(text))
    ]
    validate_file_payload(entities, raw_text=text)
    return entities


def detect_section_cues(text: str) -> tuple[SectionCue, ...]:
    """Find numbered section headers and classify them with tolerant cues."""

    cues: list[SectionCue] = []
    for match in re.finditer(r"(?m)^\s*\d{1,2}\.\s*(?P<header>[^\r\n]{1,80})", text):
        header = match.group("header").strip()
        cues.append(
            SectionCue(
                start=match.start(),
                end=match.end(),
                text=header,
                label=_section_label(header),
            )
        )
    return tuple(cues)


def section_cue_at(text: str, position: int) -> SectionCue | None:
    """Return the nearest preceding numbered section cue for a raw offset."""

    cue_at_position: SectionCue | None = None
    for cue in detect_section_cues(text):
        if cue.start > position:
            break
        cue_at_position = cue
    return cue_at_position


def _terminology_entries(root: str | Path) -> Iterable[LexiconEntry]:
    indexes = build_default_terminology_indexes(root)
    for index_name, entity_type in (("icd10", DIAGNOSIS), ("rxnorm", MEDICATION)):
        index = indexes[index_name]
        for entries in index.entries_by_normalized_text.values():
            for entry in entries:
                yield LexiconEntry(entry.text, entity_type, entry.provenance)


def _training_phrase_entries(
    root: str | Path,
    *,
    splits: tuple[str, ...],
) -> Iterable[LexiconEntry]:
    root_path = Path(root)
    manifest = _read_json(root_path / "manifest.json")
    for split in splits:
        split_info = manifest.get("splits", {}).get(split, {})
        split_path = root_path / split_info.get("path", "")
        for record in _read_jsonl(split_path):
            for entity in record.get("entities", []):
                entity_type = entity.get("type")
                if entity_type in OFFICIAL_ENTITY_TYPES:
                    yield LexiconEntry(
                        entity["text"],
                        entity_type,
                        f"training_{split}_phrase",
                    )


def _extract_lab_candidates(text: str) -> list[_SpanCandidate]:
    candidates: list[_SpanCandidate] = []
    for match in re.finditer(
        r"(?P<name>[A-Z][A-Z0-9%]{1,})\s*:\s*(?P<result>\d+(?:[,.]\d+)?)",
        text,
    ):
        candidates.append(
            _SpanCandidate(match.start("name"), match.end("name"), LAB_NAME, "lab_regex")
        )
        candidates.append(
            _SpanCandidate(
                match.start("result"),
                match.end("result"),
                LAB_RESULT,
                "lab_regex",
            )
        )

    for match in re.finditer(
        r"(?P<name>[A-Za-z][A-Za-z0-9%]{1,8})\s*\([^)]+\)\s+"
        r"(?:(?:l(?:a|à))|(?:(?:tang|tăng)(?:\s+\S+){0,3}?\s+(?:len|lên)))"
        r"\s*(?P<result>[-+]?\d+(?:[,.]\d+)?)",
        text,
        flags=re.IGNORECASE,
    ):
        candidates.append(
            _SpanCandidate(
                match.start("name"),
                match.end("name"),
                LAB_NAME,
                "lab_explanation_regex",
            )
        )
        candidates.append(
            _SpanCandidate(
                match.start("result"),
                match.end("result"),
                LAB_RESULT,
                "lab_explanation_regex",
            )
        )

    for match in re.finditer(
        r"(?P<name>[A-Za-z]+(?:\s+mau)?)\s+(?P<result>\d+(?:[,.]\d+)?\s*[A-Za-z/%]+)",
        text,
        flags=re.IGNORECASE,
    ):
        name = match.group("name")
        if _fold_text(name).strip() not in {"glucose", "glucose mau"}:
            continue
        candidates.append(
            _SpanCandidate(match.start("name"), match.end("name"), LAB_NAME, "lab_regex")
        )
        candidates.append(
            _SpanCandidate(
                match.start("result"),
                match.end("result"),
                LAB_RESULT,
                "lab_regex",
            )
        )
    return candidates


def _combine_adjacent_diagnosis_candidates(
    text: str,
    candidates: list[_SpanCandidate],
) -> list[_SpanCandidate]:
    diagnosis_spans = sorted(
        (candidate for candidate in candidates if candidate.entity_type == DIAGNOSIS),
        key=lambda candidate: (candidate.start, candidate.end, candidate.source),
    )
    combined: list[_SpanCandidate] = []
    for left, right in zip(diagnosis_spans, diagnosis_spans[1:]):
        if not _has_diagnosis_cue(text, left.start):
            continue
        if re.fullmatch(r"\s+", text[left.end : right.start] or ""):
            combined.append(
                _SpanCandidate(
                    start=left.start,
                    end=right.end,
                    entity_type=DIAGNOSIS,
                    source="diagnosis_context_combination",
                )
            )
    return combined


def _contextual_type(
    text: str,
    start: int,
    end: int,
    entity_type: str,
    section_cues: Sequence[SectionCue],
) -> str:
    if entity_type == DIAGNOSIS and not _has_diagnosis_cue(text, start):
        surface = _fold_text(text[start:end]).strip()
        cue = _section_cue_from_cues(section_cues, start)
        if surface in {"dau dau", "sot"} and (
            cue is None or cue.label not in {"assessment", "diagnosis"}
        ):
            return SYMPTOM
    return entity_type


def _has_diagnosis_cue(text: str, start: int) -> bool:
    prefix = _fold_text(text[max(0, start - 32) : start])
    local_clause = re.split(r"[,.;]", prefix)[-1]
    return "chan doan" in local_clause or "phan biet" in local_clause


def _section_cue_from_cues(
    section_cues: Sequence[SectionCue],
    position: int,
) -> SectionCue | None:
    cue_at_position: SectionCue | None = None
    for cue in section_cues:
        if cue.start > position:
            break
        cue_at_position = cue
    return cue_at_position


def _section_label(header: str) -> str:
    folded = _fold_text(header)
    tokens = set(re.findall(r"[a-z0-9]+", folded))
    if "thuoc" in tokens:
        return "medications"
    if {"ket", "qua"} <= tokens and "xet" in tokens:
        return "labs"
    if "danh" in tokens and "gia" in tokens:
        return "assessment"
    if "chan" in tokens and "doan" in tokens:
        return "diagnosis"
    if "ke" in tokens and "hoach" in tokens:
        return "plan"
    if "tien" in tokens and "su" in tokens and "gia" in tokens:
        return "family_history"
    if "benh" in tokens and "su" in tokens and ({"hien", "tai"} & tokens or "hin" in tokens):
        return "current_history"
    if "tien" in tokens and "su" in tokens:
        return "history"
    return "unknown"


def _select_non_overlapping(candidates: list[_SpanCandidate]) -> list[_SpanCandidate]:
    selected: list[_SpanCandidate] = []
    for candidate in sorted(
        candidates,
        key=lambda item: (
            -item.text_length,
            TYPE_PRIORITY[item.entity_type],
            item.start,
            item.end,
        ),
    ):
        if any(_overlaps(candidate, existing) for existing in selected):
            continue
        selected.append(candidate)
    return sorted(selected, key=lambda item: (item.start, item.end, item.entity_type))


def _to_entity(text: str, candidate: _SpanCandidate) -> dict[str, Any]:
    return {
        "text": text[candidate.start : candidate.end],
        "position": [candidate.start, candidate.end],
        "type": candidate.entity_type,
        "assertions": [],
        "candidates": [],
    }


def _find_phrase(folded_text: str, folded_phrase: str) -> Iterable[re.Match[str]]:
    escaped = re.escape(folded_phrase)
    return re.finditer(
        rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])",
        folded_text,
    )


def _fold_text(text: str) -> str:
    folded = unicodedata.normalize("NFD", text.casefold())
    return "".join(
        _fold_char(char)
        for char in folded
        if unicodedata.category(char) != "Mn"
    )


def _fold_char(char: str) -> str:
    if char in {"đ", "Đ"}:
        return "d"
    return char


def _overlaps(left: _SpanCandidate, right: _SpanCandidate) -> bool:
    return left.start < right.end and right.start < left.end


def _read_json(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, Mapping):
        return {}
    return data


def _read_jsonl(path: Path) -> Iterable[Mapping[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if isinstance(record, Mapping):
                yield record
