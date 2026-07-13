"""Candidate-set linking baselines and diagnostics."""

from clinical_nlp.linking.candidate_set import (
    CandidateScore,
    CandidateSetLinker,
    LinkerConfig,
)
from clinical_nlp.linking.metrics import evaluate_candidate_linking

__all__ = [
    "CandidateScore",
    "CandidateSetLinker",
    "LinkerConfig",
    "evaluate_candidate_linking",
]
