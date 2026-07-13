"""Evaluate the US-007 candidate-set linker on seed/dev data."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.assertions import RuleBasedAssertionPredictor  # noqa: E402
from clinical_nlp.extraction import build_default_extractor  # noqa: E402
from clinical_nlp.extraction.metrics import load_gold_records  # noqa: E402
from clinical_nlp.linking import CandidateSetLinker, evaluate_candidate_linking  # noqa: E402
from clinical_nlp.linking.candidate_set import DEFAULT_TYPE_CONFIGS, DIAGNOSIS, MEDICATION  # noqa: E402


EntityKey = tuple[int, int, str]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate candidate linking diagnostics.")
    parser.add_argument("--root", default="data/training", help="Training data root.")
    parser.add_argument(
        "--terminology-root",
        default="data/terminology/minimal",
        help="Local terminology root.",
    )
    parser.add_argument(
        "--min-jaccard",
        type=float,
        default=0.8,
        help="Minimum seed/dev candidate-set Jaccard for the baseline.",
    )
    args = parser.parse_args(argv)

    records = load_gold_records(args.root, splits=("seed", "dev"))
    extractor = build_default_extractor(
        training_root=args.root,
        terminology_root=args.terminology_root,
    )
    assertion_predictor = RuleBasedAssertionPredictor()
    base_entities_by_id = _base_entities_by_id(records, extractor, assertion_predictor)

    linker = CandidateSetLinker()
    predictions, retrieval_pools = _link_records(records, base_entities_by_id, linker)
    report = evaluate_candidate_linking(records, predictions, retrieval_pools)
    report["threshold_sweep"] = _threshold_sweep(records, base_entities_by_id)

    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if report["candidate_set_jaccard"] >= args.min_jaccard else 1


def _base_entities_by_id(
    records: Sequence[Mapping[str, Any]],
    extractor: Any,
    assertion_predictor: RuleBasedAssertionPredictor,
) -> dict[str, list[dict[str, Any]]]:
    entities_by_id: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        text = str(record["text"])
        extracted = extractor.extract(text)
        entities_by_id[str(record["id"])] = assertion_predictor.predict(text, extracted)
    return entities_by_id


def _link_records(
    records: Sequence[Mapping[str, Any]],
    entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    linker: CandidateSetLinker,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[EntityKey, list[str]]]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    retrieval_pools: dict[str, dict[EntityKey, list[str]]] = {}
    for record in records:
        record_id = str(record["id"])
        text = str(record["text"])
        entities = list(entities_by_id[record_id])
        retrieval_pools[record_id] = {
            _entity_key(entity): [candidate.code for candidate in linker.retrieval_pool(entity)]
            for entity in entities
        }
        predictions[record_id] = linker.link(text, entities)
    return predictions, retrieval_pools


def _threshold_sweep(
    records: Sequence[Mapping[str, Any]],
    entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[dict[str, float | int]]]:
    thresholds = (0.25, 0.5, 0.75, 1.0)
    sweep: dict[str, list[dict[str, float | int]]] = {"icd10": [], "rxnorm": []}
    for entity_type, terminology in ((DIAGNOSIS, "icd10"), (MEDICATION, "rxnorm")):
        for threshold in thresholds:
            configs = dict(DEFAULT_TYPE_CONFIGS)
            configs[entity_type] = replace(configs[entity_type], threshold=threshold)
            linker = CandidateSetLinker(configs=configs)
            predictions, retrieval_pools = _link_records(records, entities_by_id, linker)
            report = evaluate_candidate_linking(records, predictions, retrieval_pools)
            metrics = report["per_terminology"][terminology]
            sweep[terminology].append(
                {
                    "threshold": threshold,
                    "candidate_set_jaccard": metrics["candidate_set_jaccard"],
                    "retrieval_pool_recall": metrics["retrieval_pool_recall"],
                    "items": metrics["items"],
                }
            )
    return sweep


def _entity_key(entity: Mapping[str, Any]) -> EntityKey:
    start, end = entity["position"]
    return int(start), int(end), str(entity["type"])


if __name__ == "__main__":
    raise SystemExit(main())
