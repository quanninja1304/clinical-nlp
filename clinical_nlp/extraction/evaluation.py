"""Shared evaluation helpers for rule, neural, and hybrid NER ablations."""

from __future__ import annotations

import time
from typing import Any, Mapping, Protocol, Sequence

from clinical_nlp.evaluation.official_scorer import score_documents
from clinical_nlp.extraction.metrics import evaluate_extraction
from clinical_nlp.validation.official_schema import validate_file_payload


class EntityExtractor(Protocol):
    """Minimal extractor interface shared by every US-013 ablation arm."""

    def extract(self, text: str) -> list[dict[str, Any]]:
        """Return schema-shaped entities with raw, end-exclusive offsets."""


def evaluate_extractor(
    extractor: EntityExtractor,
    records: Sequence[Mapping[str, Any]],
    *,
    model_name: str,
    split: str,
) -> dict[str, Any]:
    """Evaluate one strict extraction arm on a fixed record sequence.

    The official simulator does not validate offsets against source text, so
    this helper deliberately performs raw-text schema validation first.
    """

    predicted_by_id: dict[str, list[dict[str, Any]]] = {}
    started = time.perf_counter()
    for record in records:
        record_id = str(record["id"])
        raw_text = str(record["text"])
        predicted = extractor.extract(raw_text)
        validate_file_payload(predicted, raw_text=raw_text, path=f"{record_id}.predicted")
        predicted_by_id[record_id] = predicted
    elapsed_seconds = time.perf_counter() - started

    diagnostics = evaluate_extraction(records, predicted_by_id)
    gold_documents = {
        str(record["id"]): list(record.get("entities", [])) for record in records
    }
    simulator = score_documents(gold_documents, predicted_by_id).to_dict()
    entity_count = sum(len(entities) for entities in predicted_by_id.values())

    return {
        "model": model_name,
        "split": split,
        "record_ids": [str(record["id"]) for record in records],
        "document_count": len(records),
        "predicted_entity_count": entity_count,
        "elapsed_seconds": elapsed_seconds,
        "documents_per_second": (
            len(records) / elapsed_seconds if elapsed_seconds else 0.0
        ),
        "raw_offsets_validated": True,
        "text_score": simulator["text_score"],
        "official_score_simulator": simulator,
        "diagnostics": diagnostics,
    }
