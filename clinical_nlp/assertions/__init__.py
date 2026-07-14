"""Assertion prediction baselines and diagnostics."""

from clinical_nlp.assertions.fallback import (
    GATED_LLM_ASSERTION_METHOD,
    LLM_ASSERTION_METHOD,
    RULE_ASSERTION_METHOD,
    SUPPORTED_ASSERTION_METHODS,
    AssertionFallbackError,
    AssertionIDIntegrityError,
    AssertionResponseSchemaError,
    LLMFallbackAssertionPredictor,
    build_assertion_predictor,
)
from clinical_nlp.assertions.metrics import evaluate_assertions
from clinical_nlp.assertions.rule_based import (
    AssertionConfidenceDiagnostic,
    RuleAssertionPrediction,
    RuleBasedAssertionPredictor,
)

__all__ = [
    "GATED_LLM_ASSERTION_METHOD",
    "LLM_ASSERTION_METHOD",
    "RULE_ASSERTION_METHOD",
    "SUPPORTED_ASSERTION_METHODS",
    "AssertionConfidenceDiagnostic",
    "AssertionFallbackError",
    "AssertionIDIntegrityError",
    "AssertionResponseSchemaError",
    "LLMFallbackAssertionPredictor",
    "RuleAssertionPrediction",
    "RuleBasedAssertionPredictor",
    "build_assertion_predictor",
    "evaluate_assertions",
]
