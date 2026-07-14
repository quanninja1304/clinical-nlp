"""Deterministic ICD-10/RxNorm candidate-set linker."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from clinical_nlp.linking.embedding import (
    EmbeddingHit,
    EmbeddingIndex,
    EmbeddingRetrievalError,
    TextEncoder,
    load_embedding_indexes,
)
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
    embedding_top_k: int = 20
    embedding_threshold: float | None = None
    embedding_retrieval_threshold: float | None = None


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
        embedding_threshold=0.7,
        embedding_retrieval_threshold=0.25,
    ),
    MEDICATION: LinkerConfig(
        terminology=RXNORM,
        threshold=0.8,
        max_candidates=3,
        retrieval_threshold=0.25,
        embedding_threshold=0.8,
        embedding_retrieval_threshold=0.25,
    ),
}


ALIAS_METHOD = "alias"
EMBEDDING_METHOD = "embedding"
COMBINED_METHOD = "combined"
SUPPORTED_RETRIEVAL_METHODS = (
    ALIAS_METHOD,
    EMBEDDING_METHOD,
    COMBINED_METHOD,
)

ALIAS_STATUS = "alias"
READY_STATUS = "ready"
NOT_EXERCISED_STATUS = "not_exercised"
ALIAS_FALLBACK_STATUS = "alias_fallback"
MIXED_METHOD = "mixed"

_RUNTIME_AVAILABILITY_MARKERS = (
    "cublas",
    "cuda",
    "cudnn",
    "device unavailable",
    "driver",
    "out of memory",
)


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
        method: str = ALIAS_METHOD,
        embedding_indexes: Mapping[str, EmbeddingIndex] | None = None,
        embedding_encoder: TextEncoder | None = None,
        embedding_index_dir: str | Path | None = None,
    ):
        if method not in SUPPORTED_RETRIEVAL_METHODS:
            raise ValueError(
                f"unsupported retrieval method {method!r}; "
                f"expected one of {SUPPORTED_RETRIEVAL_METHODS}"
            )
        self.indexes = dict(indexes or build_default_terminology_indexes())
        self.configs = dict(configs or DEFAULT_TYPE_CONFIGS)
        self.method = method
        self.embedding_encoder = embedding_encoder
        self.fallback_reasons: dict[str, str] = {}
        self.terminology_statuses: dict[str, str] = {}

        loaded_embedding_indexes = dict(embedding_indexes or {})
        index_load_error: str | None = None
        index_validation_errors: dict[str, str] = {}
        if embedding_indexes is None and embedding_index_dir is not None:
            try:
                loaded_embedding_indexes = load_embedding_indexes(
                    embedding_index_dir,
                    require_all=False,
                    terminology_indexes=self.indexes,
                )
            except EmbeddingRetrievalError as error:
                index_load_error = str(error)
        elif embedding_indexes is not None:
            for terminology, embedding_index in tuple(
                loaded_embedding_indexes.items()
            ):
                terminology_index = self.indexes.get(terminology)
                try:
                    if terminology_index is None:
                        raise EmbeddingRetrievalError(
                            "live terminology index is not configured"
                        )
                    embedding_index.validate_terminology(terminology_index)
                except EmbeddingRetrievalError as error:
                    loaded_embedding_indexes.pop(terminology, None)
                    index_validation_errors[terminology] = str(error)
        self.embedding_indexes = loaded_embedding_indexes
        self._preflight_embedding_availability(
            index_load_error=index_load_error,
            index_validation_errors=index_validation_errors,
        )

    @property
    def effective_method(self) -> str:
        """Return the retrieval arm actually exercised across terminologies."""

        if self.method == ALIAS_METHOD:
            return ALIAS_METHOD
        statuses = set(self.terminology_statuses.values()) - {
            NOT_EXERCISED_STATUS
        }
        if not statuses:
            return NOT_EXERCISED_STATUS
        if statuses == {ALIAS_FALLBACK_STATUS}:
            return ALIAS_METHOD
        if statuses == {READY_STATUS}:
            return self.method
        return MIXED_METHOD

    def status_report(self) -> dict[str, Any]:
        """Return deterministic per-terminology availability/execution state."""

        return {
            "requested_method": self.method,
            "effective_method": self.effective_method,
            "per_terminology": {
                terminology: {
                    "status": self.terminology_statuses[terminology],
                    "fallback_reason": self.fallback_reasons.get(terminology),
                }
                for terminology in sorted(self.terminology_statuses)
            },
            "fallback_reasons": {
                terminology: self.fallback_reasons[terminology]
                for terminology in sorted(self.fallback_reasons)
            },
        }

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
            alias_threshold=config.threshold,
            embedding_threshold=(
                config.embedding_threshold
                if config.embedding_threshold is not None
                else config.threshold
            ),
            limit=config.max_candidates,
        )

    def retrieval_pool(self, entity: Mapping[str, Any]) -> tuple[CandidateScore, ...]:
        config = self.configs.get(str(entity.get("type")))
        if config is None:
            return ()
        return self._candidates_for(
            str(entity.get("text", "")),
            config=config,
            alias_threshold=config.retrieval_threshold,
            embedding_threshold=(
                config.embedding_retrieval_threshold
                if config.embedding_retrieval_threshold is not None
                else config.retrieval_threshold
            ),
            limit=None,
        )

    def _candidates_for(
        self,
        entity_text: str,
        *,
        config: LinkerConfig,
        alias_threshold: float,
        embedding_threshold: float,
        limit: int | None,
    ) -> tuple[CandidateScore, ...]:
        normalized_queries = _normalized_query_variants(
            entity_text,
            terminology=config.terminology,
        )
        embedding_available = self._embedding_available(config.terminology)
        use_alias = self.method in {ALIAS_METHOD, COMBINED_METHOD} or not embedding_available
        use_embedding = self.method in {EMBEDDING_METHOD, COMBINED_METHOD} and embedding_available

        candidates: list[CandidateScore] = []
        if use_alias:
            candidates.extend(
                self._alias_candidates(
                    normalized_queries,
                    terminology=config.terminology,
                    threshold=alias_threshold,
                )
            )
        if use_embedding:
            try:
                embedding_candidates = self._embedding_candidates(
                    entity_text,
                    normalized_queries,
                    config=config,
                    threshold=embedding_threshold,
                )
            except (EmbeddingRetrievalError, OSError, MemoryError) as error:
                self._record_query_fallback(config.terminology, error)
                if not use_alias:
                    candidates.extend(
                        self._alias_candidates(
                            normalized_queries,
                            terminology=config.terminology,
                            threshold=alias_threshold,
                        )
                    )
            except RuntimeError as error:
                if not _is_runtime_availability_error(error):
                    raise
                self._record_query_fallback(config.terminology, error)
                if not use_alias:
                    candidates.extend(
                        self._alias_candidates(
                            normalized_queries,
                            terminology=config.terminology,
                            threshold=alias_threshold,
                        )
                    )
            else:
                candidates.extend(embedding_candidates)
                self.terminology_statuses[config.terminology] = READY_STATUS

        ordered = _merge_candidates(candidates)
        if limit is None:
            return ordered
        return ordered[:limit]

    def _embedding_available(self, terminology: str) -> bool:
        if self.method == ALIAS_METHOD:
            return False
        return self.terminology_statuses.get(terminology) in {
            NOT_EXERCISED_STATUS,
            READY_STATUS,
        }

    def _preflight_embedding_availability(
        self,
        *,
        index_load_error: str | None,
        index_validation_errors: Mapping[str, str],
    ) -> None:
        terminologies = sorted(
            {config.terminology for config in self.configs.values()}
        )
        if self.method == ALIAS_METHOD:
            self.terminology_statuses = {
                terminology: ALIAS_STATUS for terminology in terminologies
            }
            return

        for terminology in terminologies:
            reason = self._embedding_unavailable_reason(
                terminology,
                index_load_error=index_load_error,
                index_validation_error=index_validation_errors.get(terminology),
            )
            if reason is None:
                self.terminology_statuses[terminology] = NOT_EXERCISED_STATUS
            else:
                self._record_alias_fallback(terminology, reason)

    def _embedding_unavailable_reason(
        self,
        terminology: str,
        *,
        index_load_error: str | None,
        index_validation_error: str | None,
    ) -> str | None:
        if index_validation_error is not None:
            return f"embedding index validation failed: {index_validation_error}"
        if index_load_error is not None:
            return f"embedding index load failed: {index_load_error}"
        if self.embedding_encoder is None:
            return "embedding encoder is not configured"
        index = self.embedding_indexes.get(terminology)
        if index is None:
            return "embedding index is not configured"

        model_path = getattr(self.embedding_encoder, "model_path", None)
        if model_path is not None and not Path(model_path).is_dir():
            return f"local embedding model directory does not exist: {model_path}"

        encoder_model_id = getattr(self.embedding_encoder, "model_id", None)
        if encoder_model_id != index.model_id:
            return (
                "embedding encoder model_id does not match index: "
                f"{encoder_model_id!r} != {index.model_id!r}"
            )
        return None

    def _record_alias_fallback(self, terminology: str, reason: str) -> None:
        self.terminology_statuses[terminology] = ALIAS_FALLBACK_STATUS
        self.fallback_reasons[terminology] = reason

    def _record_query_fallback(self, terminology: str, error: Exception) -> None:
        self._record_alias_fallback(
            terminology,
            f"embedding query failed: {type(error).__name__}: {error}",
        )

    def _alias_candidates(
        self,
        normalized_queries: Sequence[str],
        *,
        terminology: str,
        threshold: float,
    ) -> tuple[CandidateScore, ...]:
        index = self.indexes[terminology]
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

        return tuple(sorted(best_by_code.values(), key=_candidate_sort_key))

    def _embedding_candidates(
        self,
        entity_text: str,
        normalized_queries: Sequence[str],
        *,
        config: LinkerConfig,
        threshold: float,
    ) -> tuple[CandidateScore, ...]:
        index = self.embedding_indexes[config.terminology]
        assert self.embedding_encoder is not None
        query_variants = _embedding_query_variants(
            entity_text,
            normalized_queries,
            terminology=config.terminology,
        )
        hits = index.query(
            query_variants,
            self.embedding_encoder,
            top_k=config.embedding_top_k,
            min_score=threshold,
        )
        return tuple(_embedding_candidate(hit) for hit in hits)


def _normalized_query_variants(entity_text: str, *, terminology: str) -> tuple[str, ...]:
    normalized = normalize_term_text(entity_text)
    if terminology != RXNORM:
        return (normalized,)

    variants = [normalized]
    generic_name = _strip_medication_context(normalized)
    if generic_name and generic_name not in variants:
        variants.append(generic_name)
    return tuple(variants)


def _embedding_query_variants(
    entity_text: str,
    normalized_queries: Sequence[str],
    *,
    terminology: str,
) -> tuple[str, ...]:
    variants: list[str] = []
    raw = entity_text.strip()
    if raw:
        variants.append(raw)
    for query in normalized_queries:
        if query and query not in variants:
            variants.append(query)

    if terminology == RXNORM and normalized_queries:
        generic_name = _strip_medication_context(normalized_queries[0])
        if generic_name and generic_name not in variants:
            variants.append(generic_name)
    return tuple(variants)


def _embedding_candidate(hit: EmbeddingHit) -> CandidateScore:
    return CandidateScore(
        code=hit.code,
        score=hit.score,
        terminology=hit.terminology,
        evidence=hit.evidence,
    )


def _merge_candidates(
    candidates: Sequence[CandidateScore],
) -> tuple[CandidateScore, ...]:
    best_by_code: dict[str, CandidateScore] = {}
    for candidate in candidates:
        current = best_by_code.get(candidate.code)
        if current is None:
            best_by_code[candidate.code] = candidate
            continue
        if current.terminology != candidate.terminology:
            raise ValueError(
                f"candidate code {candidate.code!r} crosses terminology boundaries"
            )
        best_by_code[candidate.code] = CandidateScore(
            code=candidate.code,
            score=max(current.score, candidate.score),
            terminology=candidate.terminology,
            evidence=";".join(sorted({current.evidence, candidate.evidence})),
        )
    return tuple(sorted(best_by_code.values(), key=_candidate_sort_key))


def _is_runtime_availability_error(error: RuntimeError) -> bool:
    message = str(error).casefold()
    return any(marker in message for marker in _RUNTIME_AVAILABILITY_MARKERS)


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
