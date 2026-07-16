"""Calibrate US-017 per-terminology selection thresholds on internal dev."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.assertions import RuleBasedAssertionPredictor  # noqa: E402
from clinical_nlp.evaluation.official_scorer import score_documents  # noqa: E402
from clinical_nlp.extraction import build_default_extractor  # noqa: E402
from clinical_nlp.extraction.metrics import load_gold_records  # noqa: E402
from clinical_nlp.linking import (  # noqa: E402
    COMBINED_METHOD,
    CandidateSetLinker,
    TransformerTextEncoder,
    load_embedding_indexes,
)
from clinical_nlp.linking.candidate_set import DIAGNOSIS, MEDICATION  # noqa: E402
from clinical_nlp.linking.cross_encoder import (  # noqa: E402
    DEFAULT_CROSS_ENCODER_CONFIGS,
    DEFAULT_CROSS_ENCODER_MODEL_PATH,
    CrossEncoderReranker,
    LocalCrossEncoderScorer,
)
from clinical_nlp.terminology import ICD10, RXNORM, build_default_terminology_indexes  # noqa: E402


THRESHOLD_GRID = tuple(value / 20 for value in range(21))
TYPE_TO_TERMINOLOGY = {DIAGNOSIS: ICD10, MEDICATION: RXNORM}


class CalibrationSetupError(RuntimeError):
    """Raised when strict calibration artifacts cannot be exercised."""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Select cross-encoder thresholds with official candidates_score."
    )
    parser.add_argument("--root", default="data/training")
    parser.add_argument("--terminology-root", default="data/terminology/minimal")
    parser.add_argument(
        "--embedding-model-path",
        default="models/us015-multilingual-embedding/model",
    )
    parser.add_argument(
        "--embedding-index-root",
        default="models/us015-multilingual-embedding/indexes",
    )
    parser.add_argument(
        "--cross-encoder-model-path",
        default=str(DEFAULT_CROSS_ENCODER_MODEL_PATH),
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    try:
        report = _calibrate(args)
    except (CalibrationSetupError, OSError, RuntimeError, ValueError) as error:
        payload = {
            "status": "error",
            "error": {
                "code": "us017_calibration_unavailable",
                "message": f"{type(error).__name__}: {error}",
            },
        }
        print(json.dumps(payload, ensure_ascii=True, sort_keys=True), file=sys.stderr)
        return 2

    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if report["runtime_config_matches_selected"] else 1


def _calibrate(args: argparse.Namespace) -> dict[str, Any]:
    records = load_gold_records(args.root, splits=("dev",))
    terminology_indexes = build_default_terminology_indexes(args.terminology_root)
    embedding_indexes = load_embedding_indexes(
        args.embedding_index_root,
        require_all=True,
        terminology_indexes=terminology_indexes,
    )
    encoder = TransformerTextEncoder(
        args.embedding_model_path,
        device=args.device,
        batch_size=args.batch_size,
    )
    pool_linker = CandidateSetLinker(
        indexes=terminology_indexes,
        method=COMBINED_METHOD,
        embedding_indexes=embedding_indexes,
        embedding_encoder=encoder,
    )
    scorer = LocalCrossEncoderScorer(
        args.cross_encoder_model_path,
        device=args.device,
        batch_size=args.batch_size,
    )
    reranker = CrossEncoderReranker(terminology_indexes, scorer)
    extractor = build_default_extractor(
        training_root=args.root,
        terminology_root=args.terminology_root,
    )
    assertion_predictor = RuleBasedAssertionPredictor()

    rows_by_id: dict[str, list[tuple[dict[str, Any], tuple[Any, ...]]]] = {}
    observed_scores: dict[str, list[float]] = {ICD10: [], RXNORM: []}
    for record in records:
        record_id = str(record["id"])
        text = str(record["text"])
        entities = assertion_predictor.predict(text, extractor.extract(text))
        rows_by_id[record_id] = []
        for entity in entities:
            if entity.get("type") not in TYPE_TO_TERMINOLOGY:
                rows_by_id[record_id].append((dict(entity), ()))
                continue
            pool = pool_linker.retrieval_pool(entity)
            ranked = reranker.rank(text, entity, pool)
            terminology = TYPE_TO_TERMINOLOGY[str(entity["type"])]
            observed_scores[terminology].extend(
                item.relevance_score for item in ranked
            )
            rows_by_id[record_id].append((dict(entity), ranked))
    if pool_linker.fallback_reasons:
        raise CalibrationSetupError(
            f"combined pool used alias fallback: {pool_linker.fallback_reasons}"
        )

    sweeps = {}
    selected = {}
    for terminology in (ICD10, RXNORM):
        sweep = []
        for threshold in THRESHOLD_GRID:
            predictions = _predictions_at_threshold(
                records,
                rows_by_id,
                target_terminology=terminology,
                threshold=threshold,
            )
            scored = score_documents(
                {
                    str(record["id"]): list(record.get("entities", []))
                    for record in records
                },
                predictions,
            ).to_dict()["per_type"]
            entity_type = DIAGNOSIS if terminology == ICD10 else MEDICATION
            selected_count = sum(
                len(entity.get("candidates", []))
                for entities in predictions.values()
                for entity in entities
                if entity.get("type") == entity_type
            )
            sweep.append(
                {
                    "threshold": threshold,
                    "candidates_score": scored[entity_type]["candidates_score"],
                    "selected_code_count": selected_count,
                    "items": scored[entity_type]["items"],
                }
            )
        winner = max(
            sweep,
            key=lambda row: (
                float(row["candidates_score"]),
                -int(row["selected_code_count"]),
                float(row["threshold"]),
            ),
        )
        sweeps[terminology] = sweep
        selected[terminology] = winner

    runtime_config = {
        terminology: {
            "threshold": DEFAULT_CROSS_ENCODER_CONFIGS[terminology].score_threshold,
            "max_candidates": DEFAULT_CROSS_ENCODER_CONFIGS[terminology].max_candidates,
        }
        for terminology in (ICD10, RXNORM)
    }
    runtime_config_matches_selected = all(
        selected[terminology]["threshold"]
        == runtime_config[terminology]["threshold"]
        for terminology in (ICD10, RXNORM)
    )
    return {
        "schema_version": "clinical-nlp-us017-threshold-calibration-v1",
        "status": "verified",
        "split": "dev",
        "official_test_usage": "forbidden",
        "metric": "official score simulator per-type candidates_score",
        "selection_policy": (
            "maximize candidates_score, then choose fewer selected codes, then "
            "the higher threshold"
        ),
        "threshold_grid": list(THRESHOLD_GRID),
        "selected": selected,
        "runtime_config": runtime_config,
        "runtime_config_matches_selected": runtime_config_matches_selected,
        "sweeps": sweeps,
        "observed_score_ranges": {
            terminology: {
                "min": min(scores) if scores else None,
                "max": max(scores) if scores else None,
                "count": len(scores),
            }
            for terminology, scores in observed_scores.items()
        },
        "model": scorer.runtime_metadata(),
        "retrieval_pool_method": "combined",
        "retrieval_fallback_used": False,
        "dev_is_reused_for_reported_evaluation": True,
        "limitation": (
            "The committed fixture has no separate reranker validation split; "
            "threshold calibration and reported internal evaluation both use dev."
        ),
    }


def _predictions_at_threshold(
    records: Sequence[Mapping[str, Any]],
    rows_by_id: Mapping[str, Sequence[tuple[dict[str, Any], tuple[Any, ...]]]],
    *,
    target_terminology: str,
    threshold: float,
) -> dict[str, list[dict[str, Any]]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        record_id = str(record["id"])
        entities = []
        for entity, ranked in rows_by_id[record_id]:
            updated = dict(entity)
            terminology = TYPE_TO_TERMINOLOGY.get(str(entity.get("type")))
            if terminology == target_terminology:
                limit = DEFAULT_CROSS_ENCODER_CONFIGS[terminology].max_candidates
                updated["candidates"] = [
                    item.code
                    for item in ranked
                    if item.relevance_score >= threshold
                ][:limit]
            elif terminology is not None:
                updated["candidates"] = []
            entities.append(updated)
        predictions[record_id] = entities
    return predictions


if __name__ == "__main__":
    raise SystemExit(main())
