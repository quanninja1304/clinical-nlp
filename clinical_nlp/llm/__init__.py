"""Local, self-hosted LLM adapter primitives."""

from clinical_nlp.llm.adapter import (
    DEFAULT_CEILING_LLM_PATH,
    DEFAULT_SMALL_LLM_PATH,
    GenerationResult,
    LLMAdapterError,
    LLMGenerator,
    LLMInputTooLongError,
    LLMUnavailableError,
    LocalTransformersLLM,
    StrictJSONError,
    parse_strict_json_object,
)
from clinical_nlp.llm.reranking import (
    DEFAULT_LLM_RERANK_MAX_CANDIDATES,
    RERANK_SYSTEM_PROMPT,
    EntityKey,
    EntityPool,
    LLMDocumentRerankResult,
    LLMFixedPoolReranker,
    LLMRerankedEntity,
    LLMRerankingError,
    LLMRerankingInputError,
    LLMRerankingResponseError,
)

__all__ = [
    "DEFAULT_CEILING_LLM_PATH",
    "DEFAULT_LLM_RERANK_MAX_CANDIDATES",
    "DEFAULT_SMALL_LLM_PATH",
    "EntityKey",
    "EntityPool",
    "GenerationResult",
    "LLMAdapterError",
    "LLMDocumentRerankResult",
    "LLMFixedPoolReranker",
    "LLMGenerator",
    "LLMInputTooLongError",
    "LLMRerankedEntity",
    "LLMRerankingError",
    "LLMRerankingInputError",
    "LLMRerankingResponseError",
    "LLMUnavailableError",
    "LocalTransformersLLM",
    "RERANK_SYSTEM_PROMPT",
    "StrictJSONError",
    "parse_strict_json_object",
]
