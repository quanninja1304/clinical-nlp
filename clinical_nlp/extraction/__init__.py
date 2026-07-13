"""Entity extraction and type classification baselines."""

from clinical_nlp.extraction.metrics import evaluate_exact_component, evaluate_extraction
from clinical_nlp.extraction.rule_based import (
    RuleBasedEntityExtractor,
    SectionCue,
    build_default_extractor,
    detect_section_cues,
    extract_lab_prepass_entities,
    section_cue_at,
)

__all__ = [
    "RuleBasedEntityExtractor",
    "SectionCue",
    "build_default_extractor",
    "detect_section_cues",
    "evaluate_exact_component",
    "evaluate_extraction",
    "extract_lab_prepass_entities",
    "section_cue_at",
]
