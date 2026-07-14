"""Local sequence-pair cross-encoder reranking for terminology candidates.

The reranker is deliberately downstream of candidate retrieval.  It can only
rescore codes supplied in a :class:`~clinical_nlp.linking.CandidateScore`
pool and therefore cannot invent an ICD-10 or RxNorm code.  Text formatting is
kept in pure helper functions so pair construction and training-data contracts
can be verified without loading Transformers or model weights.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from clinical_nlp.linking.candidate_set import (
    ALIAS_METHOD,
    COMBINED_METHOD,
    DIAGNOSIS,
    MEDICATION,
    CandidateScore,
    CandidateSetLinker,
    SUPPORTED_RETRIEVAL_METHODS,
)
from clinical_nlp.terminology import ICD10, RXNORM, TerminologyIndex
from clinical_nlp.validation.official_schema import validate_file_payload


DEFAULT_CROSS_ENCODER_ROOT = Path("models/us017-cross-encoder")
DEFAULT_CROSS_ENCODER_MODEL_PATH = DEFAULT_CROSS_ENCODER_ROOT / "checkpoint-final"
DEFAULT_CROSS_ENCODER_BASE_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
DEFAULT_CROSS_ENCODER_BASE_REVISION = (
    "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
)
DEFAULT_CROSS_ENCODER_MODEL_ID = (
    f"{DEFAULT_CROSS_ENCODER_BASE_MODEL}@{DEFAULT_CROSS_ENCODER_BASE_REVISION}"
    ":us017-sequence-pair-classifier"
)
CROSS_ENCODER_METHOD = "cross_encoder"
SUPPORTED_CANDIDATE_METHODS = (
    *SUPPORTED_RETRIEVAL_METHODS,
    CROSS_ENCODER_METHOD,
)

TYPE_TO_TERMINOLOGY = {
    DIAGNOSIS: ICD10,
    MEDICATION: RXNORM,
}

_RUNTIME_AVAILABILITY_MARKERS = (
    "cublas",
    "cuda",
    "cudnn",
    "device unavailable",
    "driver",
    "out of memory",
)


class CrossEncoderError(RuntimeError):
    """Base error for invalid or unavailable cross-encoder execution."""


class CrossEncoderUnavailableError(CrossEncoderError):
    """Raised when the requested local neural reranker cannot be exercised."""


class CrossEncoderInputError(CrossEncoderError):
    """Raised when a pair or candidate pool violates the reranking contract."""


@dataclass(frozen=True)
class CrossEncoderSelectionConfig:
    """Calibrated candidate selection for one terminology."""

    score_threshold: float
    max_candidates: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.score_threshold):
            raise ValueError("cross-encoder score_threshold must be finite")
        if not 0.0 <= self.score_threshold <= 1.0:
            raise ValueError("cross-encoder score_threshold must be between 0 and 1")
        if self.max_candidates <= 0:
            raise ValueError("cross-encoder max_candidates must be positive")


DEFAULT_CROSS_ENCODER_CONFIGS = {
    ICD10: CrossEncoderSelectionConfig(score_threshold=0.55, max_candidates=5),
    RXNORM: CrossEncoderSelectionConfig(score_threshold=0.5, max_candidates=3),
}


@dataclass(frozen=True)
class CrossEncoderPair:
    """One deterministic entity/candidate sequence-pair example."""

    code: str
    terminology: str
    pair_a: str
    pair_b: str
    retrieval_score: float
    retrieval_evidence: str
    label: int | None = None


@dataclass(frozen=True)
class RerankedCandidate:
    """A retrieved candidate with its local cross-encoder relevance score."""

    candidate: CandidateScore
    relevance_score: float

    @property
    def code(self) -> str:
        return self.candidate.code

    @property
    def terminology(self) -> str:
        return self.candidate.terminology


@runtime_checkable
class PairScorer(Protocol):
    """Minimal injectable scorer used by training/eval and focused tests."""

    model_id: str

    def score(self, pairs: Sequence[CrossEncoderPair]) -> Sequence[float]:
        """Return one relevance probability in ``[0, 1]`` per pair."""


class LocalCrossEncoderScorer:
    """Score sequence pairs with a classifier loaded strictly from local files."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_CROSS_ENCODER_MODEL_PATH,
        *,
        device: str = "cpu",
        batch_size: int = 32,
        max_length: int = 256,
        model_id: str = DEFAULT_CROSS_ENCODER_MODEL_ID,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        if not model_id.strip():
            raise ValueError("model_id must not be empty")
        self.model_path = Path(model_path)
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.model_id = model_id
        self._tokenizer = None
        self._model = None
        self._torch = None

    @property
    def parameter_count(self) -> int:
        """Measure parameters from the executable local checkpoint."""

        self._load()
        assert self._model is not None
        return sum(int(parameter.numel()) for parameter in self._model.parameters())

    def runtime_metadata(self) -> dict[str, object]:
        """Return runtime/provenance fields suitable for verification evidence."""

        return {
            "model_id": self.model_id,
            "model_name": DEFAULT_CROSS_ENCODER_BASE_MODEL,
            "base_revision": DEFAULT_CROSS_ENCODER_BASE_REVISION,
            "model_path": self.model_path.as_posix(),
            "device": self.device,
            "parameter_count": self.parameter_count,
            "uses_external_api": False,
            "normal_inference_network_required": False,
            "classifier_backend": "transformers-auto-sequence-classification",
            "max_length": self.max_length,
        }

    def preflight_availability(self) -> None:
        """Fail cheaply when the optional local checkpoint root is absent."""

        if not self.model_path.is_dir():
            raise CrossEncoderUnavailableError(
                "local cross-encoder checkpoint directory does not exist: "
                f"{self.model_path}"
            )

    def score(self, pairs: Sequence[CrossEncoderPair]) -> tuple[float, ...]:
        """Return sigmoid relevance scores for deterministic sequence pairs."""

        rows = tuple(pairs)
        if not rows:
            return ()
        self._load()
        assert self._torch is not None
        assert self._tokenizer is not None
        assert self._model is not None

        scores: list[float] = []
        torch = self._torch
        with torch.inference_mode():
            for start in range(0, len(rows), self.batch_size):
                batch = rows[start : start + self.batch_size]
                encoded = self._tokenizer(
                    [pair.pair_a for pair in batch],
                    [pair.pair_b for pair in batch],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                logits = self._model(**encoded).logits
                if logits.ndim != 2 or logits.shape != (len(batch), 1):
                    raise CrossEncoderUnavailableError(
                        "local cross-encoder must emit exactly one relevance logit "
                        f"per pair, received shape {tuple(logits.shape)}"
                    )
                probabilities = torch.sigmoid(logits[:, 0])
                scores.extend(
                    float(value)
                    for value in probabilities.detach().cpu().to(torch.float32).tolist()
                )
        _validate_scores(scores, expected_count=len(rows))
        return tuple(scores)

    def _load(self) -> None:
        if self._model is not None:
            return
        self.preflight_availability()

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as error:  # pragma: no cover - environment-specific guard
            raise CrossEncoderUnavailableError(
                "torch and transformers are required for local cross-encoder inference"
            ) from error
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise CrossEncoderUnavailableError(
                f"CUDA cross-encoder device requested but unavailable: {self.device}"
            )

        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_path),
                local_files_only=True,
                # Transformers 4.57 can misclassify this multilingual BERT
                # tokenizer as a Mistral tokenizer when files share a local dir.
                fix_mistral_regex=False,
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                str(self.model_path),
                local_files_only=True,
            )
        except (OSError, ValueError) as error:
            raise CrossEncoderUnavailableError(
                f"failed to load local cross-encoder from {self.model_path}: {error}"
            ) from error
        if int(getattr(model.config, "num_labels", 0)) != 1:
            raise CrossEncoderUnavailableError(
                "local cross-encoder checkpoint must declare num_labels=1"
            )
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model.to(self.device)
        self._model.eval()


class CrossEncoderReranker:
    """Rerank and select only candidates supplied by an upstream pool."""

    def __init__(
        self,
        terminology_indexes: Mapping[str, TerminologyIndex],
        scorer: PairScorer,
        *,
        configs: Mapping[str, CrossEncoderSelectionConfig] | None = None,
        context_chars: int = 128,
    ):
        if context_chars < 0:
            raise ValueError("context_chars must be non-negative")
        self.terminology_indexes = dict(terminology_indexes)
        self.scorer = scorer
        self.configs = dict(configs or DEFAULT_CROSS_ENCODER_CONFIGS)
        self.context_chars = context_chars

    def rank(
        self,
        raw_text: str,
        entity: Mapping[str, Any],
        candidate_pool: Sequence[CandidateScore],
    ) -> tuple[RerankedCandidate, ...]:
        """Score the fixed pool and order by relevance descending, then code."""

        pool = tuple(candidate_pool)
        if not pool:
            return ()
        terminology = _entity_terminology(entity)
        index = self.terminology_indexes.get(terminology)
        if index is None:
            raise CrossEncoderInputError(
                f"terminology index is not configured for {terminology}"
            )
        pairs = build_pair_examples(
            raw_text,
            entity,
            pool,
            index,
            context_chars=self.context_chars,
        )
        try:
            raw_scores = self.scorer.score(pairs)
        except CrossEncoderError:
            raise
        except (OSError, MemoryError) as error:
            raise CrossEncoderUnavailableError(
                f"local cross-encoder scoring failed: {type(error).__name__}: {error}"
            ) from error
        except RuntimeError as error:
            if not _is_runtime_availability_error(error):
                raise
            raise CrossEncoderUnavailableError(
                f"local cross-encoder scoring failed: {type(error).__name__}: {error}"
            ) from error
        scores = _validate_scores(raw_scores, expected_count=len(pairs))
        candidates_by_code = {candidate.code: candidate for candidate in pool}
        ranked = tuple(
            RerankedCandidate(
                candidate=candidates_by_code[pair.code],
                relevance_score=score,
            )
            for pair, score in zip(pairs, scores, strict=True)
        )
        return tuple(sorted(ranked, key=lambda item: (-item.relevance_score, item.code)))

    def select(
        self,
        raw_text: str,
        entity: Mapping[str, Any],
        candidate_pool: Sequence[CandidateScore],
    ) -> tuple[CandidateScore, ...]:
        """Apply the per-terminology threshold and maximum candidate count."""

        terminology = _entity_terminology(entity)
        config = self.configs.get(terminology)
        if config is None:
            raise CrossEncoderInputError(
                f"cross-encoder selection config is not defined for {terminology}"
            )
        ranked = self.rank(raw_text, entity, candidate_pool)
        selected = tuple(
            CandidateScore(
                code=item.code,
                score=item.relevance_score,
                terminology=item.terminology,
                evidence=(
                    f"cross_encoder:{self.scorer.model_id};"
                    f"retrieval:{item.candidate.evidence}"
                ),
            )
            for item in ranked
            if item.relevance_score >= config.score_threshold
        )[: config.max_candidates]
        input_codes = {candidate.code for candidate in candidate_pool}
        if not {candidate.code for candidate in selected} <= input_codes:
            raise AssertionError("cross-encoder selected a code outside the input pool")
        return selected

    def link_entity(
        self,
        raw_text: str,
        entity: Mapping[str, Any],
        candidate_pool: Sequence[CandidateScore],
    ) -> dict[str, Any]:
        """Copy an entity and replace only its candidate-code list."""

        selected = self.select(raw_text, entity, candidate_pool)
        updated = dict(entity)
        updated["candidates"] = [candidate.code for candidate in selected]
        return updated


class CrossEncoderCandidateLinker:
    """Batch-safe adapter over one fixed combined pool and a local reranker.

    Strict evaluation invokes :class:`CrossEncoderReranker` directly.  This
    adapter is only for ordinary batch inference, where an optional missing
    model/index/device must not crash the submission pipeline.  Any expected
    neural availability failure discards partial reranking for the document
    and delegates the complete entity list to the unchanged alias linker.
    """

    def __init__(
        self,
        pool_linker: CandidateSetLinker,
        reranker: CrossEncoderReranker,
        alias_linker: CandidateSetLinker,
    ):
        if pool_linker.method != COMBINED_METHOD:
            raise ValueError("cross-encoder pool linker must use combined retrieval")
        if alias_linker.method != ALIAS_METHOD:
            raise ValueError("cross-encoder fallback linker must use alias retrieval")
        self.pool_linker = pool_linker
        self.reranker = reranker
        self.alias_linker = alias_linker
        self._exercised = False
        self._fallback_reason: str | None = None

        pool_reason = self._pool_fallback_reason()
        if pool_reason is not None:
            self._activate_fallback(pool_reason)
        else:
            preflight = getattr(self.reranker.scorer, "preflight_availability", None)
            if callable(preflight):
                try:
                    preflight()
                except CrossEncoderUnavailableError as error:
                    self._activate_fallback(str(error))

    @property
    def effective_method(self) -> str:
        if self._fallback_reason is not None:
            return ALIAS_METHOD
        if self._exercised:
            return CROSS_ENCODER_METHOD
        return "not_exercised"

    def link(
        self,
        text: str,
        entities: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Rerank each linkable entity or atomically use alias for the document."""

        rows = tuple(entities)
        if self._fallback_reason is not None:
            return self.alias_linker.link(text, rows)

        linked: list[dict[str, Any]] = []
        try:
            for entity in rows:
                if str(entity.get("type", "")) not in TYPE_TO_TERMINOLOGY:
                    updated = dict(entity)
                    updated["candidates"] = []
                    linked.append(updated)
                    continue

                candidate_pool = self.pool_linker.retrieval_pool(entity)
                pool_reason = self._pool_fallback_reason()
                if pool_reason is not None:
                    self._activate_fallback(pool_reason)
                    return self.alias_linker.link(text, rows)
                linked.append(
                    self.reranker.link_entity(text, entity, candidate_pool)
                )
                self._exercised = True
        except CrossEncoderUnavailableError as error:
            self._activate_fallback(
                f"cross-encoder unavailable: {type(error).__name__}: {error}"
            )
            return self.alias_linker.link(text, rows)

        validate_file_payload(linked, raw_text=text)
        return linked

    def status_report(self) -> dict[str, Any]:
        """Expose requested/effective mode and any explicit alias fallback."""

        pool_status = self.pool_linker.status_report()
        fallback_used = self._fallback_reason is not None
        if fallback_used:
            per_terminology = {
                terminology: {
                    "status": "alias_fallback",
                    "fallback_reason": self._fallback_reason,
                }
                for terminology in (ICD10, RXNORM)
            }
            fallback_reasons = {CROSS_ENCODER_METHOD: self._fallback_reason}
        else:
            per_terminology = dict(pool_status.get("per_terminology", {}))
            fallback_reasons = {}
        return {
            "requested_method": CROSS_ENCODER_METHOD,
            "effective_method": self.effective_method,
            "pool_method": COMBINED_METHOD,
            "fallback": {
                "used": fallback_used,
                "reason": self._fallback_reason,
            },
            "per_terminology": per_terminology,
            "fallback_reasons": fallback_reasons,
            "pool_linker": pool_status,
        }

    def _pool_fallback_reason(self) -> str | None:
        reasons = self.pool_linker.status_report().get("fallback_reasons", {})
        if not isinstance(reasons, Mapping) or not reasons:
            return None
        details = "; ".join(
            f"{terminology}: {reasons[terminology]}"
            for terminology in sorted(reasons)
        )
        return f"combined retrieval unavailable: {details}"

    def _activate_fallback(self, reason: str) -> None:
        if self._fallback_reason is None:
            self._fallback_reason = reason


def build_mention_context(
    raw_text: str,
    entity: Mapping[str, Any],
    *,
    context_chars: int = 128,
) -> str:
    """Format raw mention plus bounded left/right context without changing offsets."""

    if context_chars < 0:
        raise ValueError("context_chars must be non-negative")
    start, end, mention = _validated_entity_span(raw_text, entity)
    left = raw_text[max(0, start - context_chars) : start]
    right = raw_text[end : min(len(raw_text), end + context_chars)]
    return (
        f"mention: {mention}\n"
        f"context_before: {left}\n"
        f"context_after: {right}"
    )


def build_candidate_text(code: str, terminology_index: TerminologyIndex) -> str:
    """Format names plus a truthful terminology-backed short description."""

    term = terminology_index.terms_by_code.get(code)
    if term is None:
        raise CrossEncoderInputError(
            f"candidate code {code!r} is absent from {terminology_index.terminology}"
        )
    synonyms = tuple(sorted(set(term.synonyms), key=_text_sort_key))
    aliases = tuple(
        sorted({alias.text for alias in term.aliases}, key=_text_sort_key)
    )
    short_description = (
        f"{term.preferred_name} "
        f"({terminology_index.terminology} code {term.code})"
    )
    return (
        f"preferred_name: {term.preferred_name}\n"
        f"synonyms: {_joined_or_unavailable(synonyms)}\n"
        f"aliases: {_joined_or_unavailable(aliases)}\n"
        f"short_description: {short_description}"
    )


def build_pair_examples(
    raw_text: str,
    entity: Mapping[str, Any],
    candidate_pool: Sequence[CandidateScore],
    terminology_index: TerminologyIndex,
    *,
    positive_codes: Sequence[str] | None = None,
    context_chars: int = 128,
) -> tuple[CrossEncoderPair, ...]:
    """Build code-ordered positive/negative examples from one retrieved pool."""

    entity_terminology = _entity_terminology(entity)
    if terminology_index.terminology != entity_terminology:
        raise CrossEncoderInputError(
            "entity type and terminology index do not match: "
            f"{entity_terminology!r} != {terminology_index.terminology!r}"
        )
    pair_a = build_mention_context(
        raw_text,
        entity,
        context_chars=context_chars,
    )
    positives = None if positive_codes is None else frozenset(map(str, positive_codes))
    pool_by_code: dict[str, CandidateScore] = {}
    for candidate in candidate_pool:
        if candidate.terminology != entity_terminology:
            raise CrossEncoderInputError(
                f"candidate {candidate.code!r} crosses terminology boundary: "
                f"{candidate.terminology!r} != {entity_terminology!r}"
            )
        if candidate.code in pool_by_code:
            raise CrossEncoderInputError(
                f"candidate pool contains duplicate code {candidate.code!r}"
            )
        if not math.isfinite(candidate.score):
            raise CrossEncoderInputError(
                f"candidate {candidate.code!r} has a non-finite retrieval score"
            )
        pool_by_code[candidate.code] = candidate

    if positives is not None:
        missing_positives = sorted(positives - set(pool_by_code))
        if missing_positives:
            raise CrossEncoderInputError(
                "positive code(s) are absent from the retrieved candidate pool: "
                f"{missing_positives}"
            )

    pairs = []
    for code in sorted(pool_by_code):
        candidate = pool_by_code[code]
        pairs.append(
            CrossEncoderPair(
                code=code,
                terminology=entity_terminology,
                pair_a=pair_a,
                pair_b=build_candidate_text(code, terminology_index),
                retrieval_score=float(candidate.score),
                retrieval_evidence=candidate.evidence,
                label=None if positives is None else int(code in positives),
            )
        )
    return tuple(pairs)


def _entity_terminology(entity: Mapping[str, Any]) -> str:
    entity_type = str(entity.get("type", ""))
    terminology = TYPE_TO_TERMINOLOGY.get(entity_type)
    if terminology is None:
        raise CrossEncoderInputError(
            "cross-encoder reranking only supports diagnosis and medication "
            f"entities, received {entity_type!r}"
        )
    return terminology


def _validated_entity_span(
    raw_text: str,
    entity: Mapping[str, Any],
) -> tuple[int, int, str]:
    position = entity.get("position")
    if (
        not isinstance(position, Sequence)
        or isinstance(position, (str, bytes))
        or len(position) != 2
        or isinstance(position[0], bool)
        or isinstance(position[1], bool)
        or not isinstance(position[0], int)
        or not isinstance(position[1], int)
    ):
        raise CrossEncoderInputError("entity position must contain two integer offsets")
    start, end = int(position[0]), int(position[1])
    if start < 0 or end < start or end > len(raw_text):
        raise CrossEncoderInputError(
            f"entity position [{start}, {end}] is outside raw text length {len(raw_text)}"
        )
    mention = entity.get("text")
    if not isinstance(mention, str):
        raise CrossEncoderInputError("entity text must be a string")
    if raw_text[start:end] != mention:
        raise CrossEncoderInputError(
            "entity text does not match its raw character offsets"
        )
    return start, end, mention


def _validate_scores(
    raw_scores: Sequence[float],
    *,
    expected_count: int,
) -> tuple[float, ...]:
    scores = tuple(float(score) for score in raw_scores)
    if len(scores) != expected_count:
        raise CrossEncoderUnavailableError(
            "local cross-encoder returned the wrong score count: "
            f"{len(scores)} != {expected_count}"
        )
    if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in scores):
        raise CrossEncoderUnavailableError(
            "local cross-encoder scores must be finite probabilities in [0, 1]"
        )
    return scores


def _joined_or_unavailable(values: Sequence[str]) -> str:
    return " | ".join(values) if values else "unavailable"


def _is_runtime_availability_error(error: RuntimeError) -> bool:
    message = str(error).casefold()
    return any(marker in message for marker in _RUNTIME_AVAILABILITY_MARKERS)


def _text_sort_key(value: str) -> tuple[str, str]:
    return value.casefold(), value


__all__ = [
    "CROSS_ENCODER_METHOD",
    "DEFAULT_CROSS_ENCODER_BASE_MODEL",
    "DEFAULT_CROSS_ENCODER_BASE_REVISION",
    "DEFAULT_CROSS_ENCODER_CONFIGS",
    "DEFAULT_CROSS_ENCODER_MODEL_ID",
    "DEFAULT_CROSS_ENCODER_MODEL_PATH",
    "DEFAULT_CROSS_ENCODER_ROOT",
    "CrossEncoderError",
    "CrossEncoderInputError",
    "CrossEncoderPair",
    "CrossEncoderCandidateLinker",
    "CrossEncoderReranker",
    "CrossEncoderSelectionConfig",
    "CrossEncoderUnavailableError",
    "LocalCrossEncoderScorer",
    "PairScorer",
    "RerankedCandidate",
    "SUPPORTED_CANDIDATE_METHODS",
    "build_candidate_text",
    "build_mention_context",
    "build_pair_examples",
]
