"""Assertion prediction baselines and diagnostics."""

from clinical_nlp.assertions.metrics import evaluate_assertions
from clinical_nlp.assertions.rule_based import RuleBasedAssertionPredictor

__all__ = [
    "RuleBasedAssertionPredictor",
    "evaluate_assertions",
]
