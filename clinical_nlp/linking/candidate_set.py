"""Deterministic ICD-10/RxNorm candidate-set linker."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from clinical_nlp.terminology import (
    ICD10,
    RXNORM,
    IndexedName,
    TerminologyIndex,
    build_default_terminology_indexes,
    normalize_term_text,
)
from clinical_nlp.validation.official_schema import (
    OFFICIAL_ENTITY_TYPES,
    validate_file_payload,
)


DIAGNOSIS = OFFICIAL_ENTITY_TYPES[3]
MEDICATION = OFFICIAL_ENTITY_TYPES[4]


@dataclass(frozen=True)
class LinkerConfig:
    terminology: str
    threshold: float
    max_candidates: int
    retrieval_threshold: float = 0.25


@dataclass(frozen=True)
class CandidateScore:
    code: str
    score: float
    terminology: str
    evidence: str


DEFAULT_TYPE_CONFIGS = {
    DIAGNOSIS: LinkerConfig(
        terminology=ICD10,
        threshold=0.5,
        max_candidates=5,
        retrieval_threshold=0.25,
    ),
    MEDICATION: LinkerConfig(
        terminology=RXNORM,
        threshold=0.8,
        max_candidates=3,
        retrieval_threshold=0.25,
    ),
}


_MEDICATION_DOSE_UNITS = frozenset(
    {
        "g",
        "gram",
        "grams",
        "iu",
        "mcg",
        "mg",
        "ml",
        "mmol",
        "unit",
        "units",
    }
)
_MEDICATION_CONTEXT_TOKENS = frozenset(
    {
        "bid",
        "daily",
        "dem",
        "hang",
        "im",
        "iv",
        "lan",
        "moi",
        "ngay",
        "oral",
        "po",
        "prn",
        "qd",
        "qhs",
        "qid",
        "sc",
        "sang",
        "tid",
        "toi",
        "uong",
        "weekly",
    }
)
_MEDICATION_LEADING_CONTEXT_TOKENS = frozenset({"dung", "tiem", "u", "uong"})
_MEDICATION_DOSE_TOKEN_RE = re.compile(
    r"\d+(?:[,.]\d+)?(?:mg|mcg|g|ml|iu|units?|%)"
)
_NUMERIC_TOKEN_RE = re.compile(r"\d+(?:[,.]\d+)?")


class CandidateSetLinker:
    """Link eligible entity text to calibrated local terminology candidate sets."""

    def __init__(
        self,
        indexes: Mapping[str, TerminologyIndex] | None = None,
        *,
        configs: Mapping[str, LinkerConfig] | None = None,
    ):
        self.indexes = dict(indexes or build_default_terminology_indexes())
        self.configs = dict(configs or DEFAULT_TYPE_CONFIGS)

    def link(
        self,
        text: str,
        entities: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        linked: list[dict[str, Any]] = []
        for entity in entities:
            updated = dict(entity)
            updated["candidates"] = [
                candidate.code for candidate in self.final_candidates(entity)
            ]
            linked.append(updated)

        validate_file_payload(linked, raw_text=text)
        return linked

    def final_candidates(self, entity: Mapping[str, Any]) -> tuple[CandidateScore, ...]:
        config = self.configs.get(str(entity.get("type")))
        if config is None:
            return ()
        return self._candidates_for(
            str(entity.get("text", "")),
            config=config,
            threshold=config.threshold,
            limit=config.max_candidates,
        )

    def retrieval_pool(self, entity: Mapping[str, Any]) -> tuple[CandidateScore, ...]:
        config = self.configs.get(str(entity.get("type")))
        if config is None:
            return ()
        return self._candidates_for(
            str(entity.get("text", "")),
            config=config,
            threshold=config.retrieval_threshold,
            limit=None,
        )

    def _candidates_for(
        self,
        entity_text: str,
        *,
        config: LinkerConfig,
        threshold: float,
        limit: int | None,
    ) -> tuple[CandidateScore, ...]:
        index = self.indexes[config.terminology]
        normalized_queries = _normalized_query_variants(
            entity_text,
            terminology=config.terminology,
        )
        best_by_code: dict[str, CandidateScore] = {}

        for entries in index.entries_by_normalized_text.values():
            for entry in entries:
                for normalized_query in normalized_queries:
                    score = _score_entry(normalized_query, entry)
                    if score < threshold:
                        continue
                    current = best_by_code.get(entry.code)
                    candidate = CandidateScore(
                        code=entry.code,
                        score=score,
                        terminology=entry.terminology,
                        evidence=_evidence(entry, normalized_queries[0], normalized_query),
                    )
                    if current is None or _candidate_sort_key(candidate) < _candidate_sort_key(current):
                        best_by_code[entry.code] = candidate

        ordered = tuple(sorted(best_by_code.values(), key=_candidate_sort_key))
        if limit is None:
            return ordered
        return ordered[:limit]


def _normalized_query_variants(entity_text: str, *, terminology: str) -> tuple[str, ...]:
    normalized = normalize_term_text(entity_text)
    if terminology != RXNORM:
        return (normalized,)

    variants = [normalized]
    generic_name = _strip_medication_context(normalized)
    if generic_name and generic_name not in variants:
        variants.append(generic_name)
    return tuple(variants)


def _strip_medication_context(normalized_text: str) -> str:
    tokens = normalized_text.split()
    while tokens and tokens[0] in _MEDICATION_LEADING_CONTEXT_TOKENS:
        tokens = tokens[1:]

    for index, token in enumerate(tokens):
        next_token = tokens[index + 1] if index + 1 < len(tokens) else ""
        if _is_medication_context_start(token, next_token):
            return " ".join(tokens[:index])
    return " ".join(tokens)


def _is_medication_context_start(token: str, next_token: str) -> bool:
    if token in _MEDICATION_CONTEXT_TOKENS:
        return True
    if token in _MEDICATION_DOSE_UNITS:
        return True
    if _MEDICATION_DOSE_TOKEN_RE.fullmatch(token):
        return True
    return bool(_NUMERIC_TOKEN_RE.fullmatch(token) and next_token in _MEDICATION_DOSE_UNITS)


def _evidence(entry: IndexedName, first_query: str, matched_query: str) -> str:
    evidence = f"{entry.kind}:{entry.text}"
    if matched_query != first_query:
        return f"{evidence}|query:{matched_query}"
    return evidence


def _score_entry(normalized_entity: str, entry: IndexedName) -> float:
    if not normalized_entity or not entry.normalized_text:
        return 0.0
    if normalized_entity == entry.normalized_text:
        return 1.0
    if _contains_phrase(normalized_entity, entry.normalized_text):
        return _coverage_score(entry.normalized_text, normalized_entity)
    if _contains_phrase(entry.normalized_text, normalized_entity):
        return 0.9 * _coverage_score(normalized_entity, entry.normalized_text)
    return 0.75 * _token_jaccard(normalized_entity, entry.normalized_text)


def _contains_phrase(text: str, phrase: str) -> bool:
    escaped = re.escape(phrase).replace(r"\ ", r"\s+")
    return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text) is not None


def _coverage_score(shorter: str, longer: str) -> float:
    shorter_tokens = shorter.split()
    longer_tokens = longer.split()
    if not shorter_tokens or not longer_tokens:
        return 0.0
    return len(shorter_tokens) / len(longer_tokens)


def _token_jaccard(left: str, right: str) -> float:
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _candidate_sort_key(candidate: CandidateScore) -> tuple[float, str]:
    return (-candidate.score, candidate.code)
