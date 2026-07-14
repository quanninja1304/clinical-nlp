"""Evaluate alias/embedding candidate linking on seed/dev data.

The embedding paths are deliberately strict at this verification boundary.
Production may fall back to alias retrieval, but an embedding ablation must not
silently report alias metrics when its local model or indexes are unavailable.
"""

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
from clinical_nlp.evaluation.official_scorer import score_documents  # noqa: E402
from clinical_nlp.extraction import build_default_extractor  # noqa: E402
from clinical_nlp.extraction.metrics import load_gold_records  # noqa: E402
from clinical_nlp.linking import CandidateSetLinker, evaluate_candidate_linking  # noqa: E402
from clinical_nlp.linking.candidate_set import DEFAULT_TYPE_CONFIGS, DIAGNOSIS, MEDICATION  # noqa: E402
from clinical_nlp.linking.cross_encoder import (  # noqa: E402
    DEFAULT_CROSS_ENCODER_MODEL_PATH,
    CrossEncoderReranker,
    LocalCrossEncoderScorer,
)
from clinical_nlp.linking.metrics import evaluate_ranking_metrics  # noqa: E402
from clinical_nlp.terminology import build_default_terminology_indexes  # noqa: E402
from clinical_nlp.validation.official_schema import validate_file_payload  # noqa: E402


EntityKey = tuple[int, int, str]
METHODS = (
    "alias",
    "embedding",
    "combined",
    "cross_encoder",
    "llm_vs_cross_encoder",
)
DEFAULT_EMBEDDING_ROOT = Path("models/us015-multilingual-embedding")
DEFAULT_EMBEDDING_MODEL_PATH = DEFAULT_EMBEDDING_ROOT / "model"
DEFAULT_EMBEDDING_INDEX_ROOT = DEFAULT_EMBEDDING_ROOT / "indexes"
REQUIRED_EMBEDDING_INDEX_FILES = ("icd10.npz", "rxnorm.npz")


class EvaluationSetupError(RuntimeError):
    """Raised when a requested ablation cannot be evaluated honestly."""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate candidate linking diagnostics.")
    parser.add_argument("--root", default="data/training", help="Training data root.")
    parser.add_argument(
        "--terminology-root",
        default="data/terminology/minimal",
        help="Local terminology root.",
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default="alias",
        help="Candidate retrieval method to evaluate (default: alias).",
    )
    parser.add_argument(
        "--embedding-model-path",
        default=str(DEFAULT_EMBEDDING_MODEL_PATH),
        help="Local self-hosted embedding model directory.",
    )
    parser.add_argument(
        "--embedding-index-root",
        default=str(DEFAULT_EMBEDDING_INDEX_ROOT),
        help="Directory containing deterministic icd10.npz and rxnorm.npz indexes.",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for embedding query encoding.",
    )
    parser.add_argument(
        "--cross-encoder-model-path",
        default=str(DEFAULT_CROSS_ENCODER_MODEL_PATH),
        help="Local self-hosted US-017 sequence-pair checkpoint directory.",
    )
    parser.add_argument(
        "--cross-encoder-device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for cross-encoder pair scoring.",
    )
    parser.add_argument(
        "--cross-encoder-batch-size",
        type=int,
        default=32,
        help="Cross-encoder pair-scoring batch size.",
    )
    parser.add_argument(
        "--cross-encoder-max-length",
        type=int,
        default=256,
        help="Maximum sequence-pair token length.",
    )
    parser.add_argument(
        "--splits",
        help=(
            "Comma-separated labeled splits. Defaults to seed,dev for legacy "
            "US-015 arms and dev for the US-017 cross-encoder arm."
        ),
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=32,
        help="Embedding encoder query batch size.",
    )
    parser.add_argument(
        "--embedding-max-length",
        type=int,
        default=128,
        help="Embedding encoder maximum token length.",
    )
    parser.add_argument(
        "--allow-alias-fallback",
        action="store_true",
        help=(
            "Explicitly allow an embedding/combined smoke check to use alias "
            "when local artifacts cannot be loaded; the JSON report marks it."
        ),
    )
    parser.add_argument(
        "--min-jaccard",
        type=float,
        default=None,
        help=(
            "Minimum candidate-set Jaccard. Defaults to 0.8 for the legacy "
            "alias check and 0.0 for embedding ablations."
        ),
    )
    parser.add_argument(
        "--min-candidates-score",
        type=float,
        default=0.0,
        help="Minimum official candidates_score component (default: 0.0).",
    )
    args = parser.parse_args(argv)

    if args.embedding_batch_size < 1:
        parser.error("--embedding-batch-size must be at least 1")
    if args.embedding_max_length < 1:
        parser.error("--embedding-max-length must be at least 1")
    if args.cross_encoder_batch_size < 1:
        parser.error("--cross-encoder-batch-size must be at least 1")
    if args.cross_encoder_max_length < 1:
        parser.error("--cross-encoder-max-length must be at least 1")

    if args.method == "cross_encoder" and args.allow_alias_fallback:
        _print_setup_error(
            args.method,
            EvaluationSetupError(
                "--allow-alias-fallback is forbidden for strict cross-encoder evaluation"
            ),
            code="cross_encoder_alias_fallback_forbidden",
        )
        return 2

    if args.method == "llm_vs_cross_encoder":
        return _report_llm_comparison_blocker(Path(args.cross_encoder_model_path))

    try:
        splits = _evaluation_splits(args.splits, method=args.method)
    except EvaluationSetupError as exc:
        _print_setup_error(
            args.method,
            exc,
            code="invalid_evaluation_splits",
        )
        return 2

    records = load_gold_records(args.root, splits=splits)
    extractor = build_default_extractor(
        training_root=args.root,
        terminology_root=args.terminology_root,
    )
    assertion_predictor = RuleBasedAssertionPredictor()
    base_entities_by_id = _base_entities_by_id(records, extractor, assertion_predictor)

    terminology_indexes = build_default_terminology_indexes(args.terminology_root)
    retrieval_method = "combined" if args.method == "cross_encoder" else args.method
    try:
        linker, effective_method, fallback = _build_linker(
            requested_method=retrieval_method,
            terminology_indexes=terminology_indexes,
            embedding_model_path=Path(args.embedding_model_path),
            embedding_index_root=Path(args.embedding_index_root),
            device=args.device,
            batch_size=args.embedding_batch_size,
            max_length=args.embedding_max_length,
            allow_alias_fallback=args.allow_alias_fallback,
        )
    except EvaluationSetupError as exc:
        _print_setup_error(args.method, exc)
        return 2

    if args.method == "cross_encoder" and (
        effective_method != "combined" or fallback["used"]
    ):
        _print_setup_error(
            args.method,
            EvaluationSetupError(
                "cross-encoder evaluation requires a strict combined retrieval pool"
            ),
            code="cross_encoder_pool_fallback_forbidden",
        )
        return 2

    cross_encoder_runtime: dict[str, Any] | None = None
    underlying_retrieval_pools: dict[str, dict[EntityKey, list[str]]] | None = None
    try:
        if args.method == "cross_encoder":
            scorer = LocalCrossEncoderScorer(
                args.cross_encoder_model_path,
                device=args.cross_encoder_device,
                batch_size=args.cross_encoder_batch_size,
                max_length=args.cross_encoder_max_length,
            )
            reranker = CrossEncoderReranker(terminology_indexes, scorer)
            (
                predictions,
                underlying_retrieval_pools,
                retrieval_pools,
            ) = _link_cross_encoder_records(
                records,
                base_entities_by_id,
                pool_linker=linker,
                reranker=reranker,
            )
            cross_encoder_runtime = {
                **scorer.runtime_metadata(),
                "selection": {
                    terminology: {
                        "score_threshold": config.score_threshold,
                        "max_candidates": config.max_candidates,
                    }
                    for terminology, config in sorted(reranker.configs.items())
                },
                "pool_method": "combined",
            }
            effective_method = "cross_encoder"
        else:
            predictions, retrieval_pools = _link_records(
                records,
                base_entities_by_id,
                linker,
            )
    except Exception as exc:  # keep verification failures concise and parseable
        if args.method in {"embedding", "combined"} and args.allow_alias_fallback:
            reason = f"embedding query failed: {type(exc).__name__}: {exc}"
            linker = CandidateSetLinker(indexes=terminology_indexes)
            predictions, retrieval_pools = _link_records(
                records,
                base_entities_by_id,
                linker,
            )
            effective_method = "alias"
            fallback = {"used": True, "reason": reason}
        else:
            _print_setup_error(args.method, exc, code="evaluation_execution_failed")
            return 2

    runtime_fallback_reasons = _linker_fallback_reasons(linker)
    if args.method != "alias" and runtime_fallback_reasons:
        reason = "; ".join(
            f"{key}: {runtime_fallback_reasons[key]}"
            for key in sorted(runtime_fallback_reasons)
        )
        if not args.allow_alias_fallback or args.method == "cross_encoder":
            _print_setup_error(
                args.method,
                EvaluationSetupError(
                    "embedding evaluation used an implicit alias fallback: " + reason
                ),
                code="implicit_alias_fallback",
            )
            return 2
        linker = CandidateSetLinker(indexes=terminology_indexes)
        predictions, retrieval_pools = _link_records(
            records,
            base_entities_by_id,
            linker,
        )
        fallback = {"used": True, "reason": reason}
        effective_method = "alias"

    linkable_gold_entities = sum(
        1
        for record in records
        for entity in record.get("entities", [])
        if entity.get("type") in {DIAGNOSIS, MEDICATION}
    )
    status_reporter = getattr(linker, "status_report", None)
    linker_status = status_reporter() if callable(status_reporter) else None
    report = evaluate_candidate_linking(records, predictions, retrieval_pools)
    report["ranking_metrics"] = evaluate_ranking_metrics(
        records,
        retrieval_pools,
    )
    if underlying_retrieval_pools is not None:
        report["underlying_retrieval_ranking_metrics"] = evaluate_ranking_metrics(
            records,
            underlying_retrieval_pools,
        )
    official_candidates = _official_candidates_report(records, predictions)
    report.update(
        {
            "schema_version": "clinical-nlp-candidate-linking-eval-v2",
            "requested_method": args.method,
            "effective_method": effective_method,
            "fallback": fallback,
            "linker_fallback_reasons": runtime_fallback_reasons,
            "linker_status": linker_status,
            "dataset": {
                "root": args.root,
                "splits": list(splits),
                "documents": len(records),
                "linkable_gold_entities": linkable_gold_entities,
            },
            "official_score_simulator": official_candidates,
            "artifacts": {
                "embedding_model_path": str(args.embedding_model_path),
                "embedding_index_root": str(args.embedding_index_root),
                "cross_encoder_model_path": str(args.cross_encoder_model_path),
                "required_for_requested_method": args.method != "alias",
            },
            "selection_config": (
                cross_encoder_runtime["selection"]
                if cross_encoder_runtime is not None
                else _selection_config(linker)
            ),
            "cross_encoder_runtime": cross_encoder_runtime,
            "threshold_sweep": (
                _threshold_sweep(
                    records,
                    base_entities_by_id,
                    terminology_indexes=terminology_indexes,
                )
                if effective_method == "alias"
                else {}
            ),
        }
    )

    min_jaccard = args.min_jaccard
    if min_jaccard is None:
        min_jaccard = 0.8 if args.method == "alias" else 0.0
    per_type_coverage = {
        entity_type: official_candidates["per_type"][entity_type]["items"] > 0
        for entity_type in (DIAGNOSIS, MEDICATION)
    }
    requested_method_exercised = (
        linkable_gold_entities > 0
        and effective_method == args.method
        and not fallback["used"]
        and not runtime_fallback_reasons
        and (
            linker_status is None
            or linker_status.get("effective_method") == args.method
            or args.method == "cross_encoder"
        )
    )
    explicit_fallback_smoke = bool(
        args.allow_alias_fallback and fallback["used"]
    )
    report["acceptance"] = {
        "min_candidate_set_jaccard": min_jaccard,
        "min_candidates_score": args.min_candidates_score,
        "per_type_coverage": per_type_coverage,
        "requested_method_exercised": requested_method_exercised,
        "explicit_fallback_smoke": explicit_fallback_smoke,
        "passed": (
            report["candidate_set_jaccard"] >= min_jaccard
            and official_candidates["overall"]["candidates_score"]
            >= args.min_candidates_score
            and all(per_type_coverage.values())
            and (requested_method_exercised or explicit_fallback_smoke)
        ),
    }

    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if report["acceptance"]["passed"] else 1


def _build_linker(
    *,
    requested_method: str,
    terminology_indexes: Mapping[str, Any],
    embedding_model_path: Path,
    embedding_index_root: Path,
    device: str,
    batch_size: int,
    max_length: int,
    allow_alias_fallback: bool,
) -> tuple[CandidateSetLinker, str, dict[str, Any]]:
    if requested_method == "alias":
        return (
            CandidateSetLinker(indexes=terminology_indexes),
            "alias",
            {"used": False, "reason": None},
        )

    try:
        _require_embedding_artifacts(embedding_model_path, embedding_index_root)
        from clinical_nlp.linking.embedding import (  # noqa: PLC0415
            TransformerTextEncoder,
            load_embedding_indexes,
        )

        embedding_indexes = load_embedding_indexes(
            embedding_index_root,
            require_all=True,
        )
        encoder = TransformerTextEncoder(
            embedding_model_path,
            device=device,
            batch_size=batch_size,
            max_length=max_length,
        )
        return (
            CandidateSetLinker(
                indexes=terminology_indexes,
                method=requested_method,
                embedding_indexes=embedding_indexes,
                embedding_encoder=encoder,
            ),
            requested_method,
            {"used": False, "reason": None},
        )
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        reason = str(exc) or exc.__class__.__name__
        if not allow_alias_fallback:
            raise EvaluationSetupError(reason) from exc
        return (
            CandidateSetLinker(indexes=terminology_indexes),
            "alias",
            {"used": True, "reason": reason},
        )


def _require_embedding_artifacts(model_path: Path, index_root: Path) -> None:
    missing = []
    if not model_path.is_dir():
        missing.append(str(model_path))
    for filename in REQUIRED_EMBEDDING_INDEX_FILES:
        path = index_root / filename
        if not path.is_file():
            missing.append(str(path))
    if missing:
        joined = ", ".join(sorted(missing))
        raise EvaluationSetupError(
            "embedding artifacts are missing; build/materialize them locally first: "
            f"{joined}"
        )


def _linker_fallback_reasons(linker: Any) -> dict[str, str]:
    reasons = getattr(linker, "fallback_reasons", {})
    if not isinstance(reasons, Mapping):
        return {"unknown": str(reasons)}
    return {str(key): str(value) for key, value in reasons.items()}


def _print_setup_error(
    method: str,
    error: Exception,
    *,
    code: str = "embedding_artifacts_unavailable",
) -> None:
    payload = {
        "error": {
            "code": code,
            "message": str(error),
        },
        "requested_method": method,
        "status": "error",
    }
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True), file=sys.stderr)


def _evaluation_splits(raw: str | None, *, method: str) -> tuple[str, ...]:
    if raw is None:
        return ("dev",) if method == "cross_encoder" else ("seed", "dev")
    splits = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not splits:
        raise EvaluationSetupError("--splits must contain at least one split")
    if len(set(splits)) != len(splits):
        raise EvaluationSetupError("--splits must not contain duplicates")
    unsupported = sorted(set(splits) - {"seed", "dev", "silver"})
    if unsupported:
        raise EvaluationSetupError(
            "candidate-linking evaluation permits labeled seed/dev/silver only; "
            f"received {unsupported}"
        )
    return splits


def _report_llm_comparison_blocker(cross_encoder_model_path: Path) -> int:
    payload = {
        "schema_version": "clinical-nlp-us017-comparison-v1",
        "status": "blocked",
        "requested_method": "llm_vs_cross_encoder",
        "comparison_completed": False,
        "blocker": {
            "code": "us014_llm_rerank_unavailable",
            "message": "LLM rerank unavailable until US-014",
            "dependency_story": "US-014",
            "dependency_status": "planned",
        },
        "cross_encoder": {
            "checkpoint_available": cross_encoder_model_path.is_dir(),
            "metrics": None,
            "metrics_command": (
                "python scripts/verify/eval_candidate_linking.py "
                "--method cross_encoder"
            ),
        },
        "llm": {
            "available": False,
            "metrics": None,
            "substitute_model_used": False,
        },
        "ensemble": {
            "evaluated": False,
            "metrics": None,
            "reason": "No real US-014 LLM reranker is available to ensemble.",
        },
    }
    print(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True))
    return 2


def _link_cross_encoder_records(
    records: Sequence[Mapping[str, Any]],
    entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    pool_linker: CandidateSetLinker,
    reranker: CrossEncoderReranker,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, dict[EntityKey, list[str]]],
    dict[str, dict[EntityKey, list[str]]],
]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    underlying_pools: dict[str, dict[EntityKey, list[str]]] = {}
    reranked_pools: dict[str, dict[EntityKey, list[str]]] = {}
    for record in records:
        record_id = str(record["id"])
        text = str(record["text"])
        linked_entities: list[dict[str, Any]] = []
        underlying_pools[record_id] = {}
        reranked_pools[record_id] = {}
        for entity in entities_by_id[record_id]:
            if entity.get("type") not in {DIAGNOSIS, MEDICATION}:
                linked_entities.append(dict(entity))
                continue

            key = _entity_key(entity)
            pool = pool_linker.retrieval_pool(entity)
            ranked = reranker.rank(text, entity, pool)
            terminology = pool_linker.configs[str(entity["type"])].terminology
            selection = reranker.configs[terminology]
            selected_codes = [
                item.code
                for item in ranked
                if item.relevance_score >= selection.score_threshold
            ][: selection.max_candidates]
            input_codes = {candidate.code for candidate in pool}
            if not set(selected_codes) <= input_codes:
                raise AssertionError(
                    "cross-encoder selected a code outside the retrieved pool"
                )

            updated = dict(entity)
            updated["candidates"] = selected_codes
            linked_entities.append(updated)
            underlying_pools[record_id][key] = [candidate.code for candidate in pool]
            reranked_pools[record_id][key] = [item.code for item in ranked]

        validate_file_payload(linked_entities, raw_text=text)
        predictions[record_id] = linked_entities
    return predictions, underlying_pools, reranked_pools


def _official_candidates_report(
    records: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    gold_documents = {
        str(record["id"]): list(record.get("entities", [])) for record in records
    }
    scored = score_documents(gold_documents, predictions).to_dict()
    metric_fields = ("candidates_score", "candidate_weight", "items")
    return {
        "component": "candidates_score",
        "overall": {field: scored[field] for field in metric_fields},
        "per_type": {
            entity_type: {
                field: scored["per_type"][entity_type][field]
                for field in metric_fields
            }
            for entity_type in (DIAGNOSIS, MEDICATION)
        },
    }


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


def _selection_config(linker: CandidateSetLinker) -> dict[str, Any]:
    selected: dict[str, Any] = {}
    for entity_type, terminology in ((DIAGNOSIS, "icd10"), (MEDICATION, "rxnorm")):
        config = linker.configs[entity_type]
        selected[terminology] = {
            "alias_threshold": config.threshold,
            "alias_retrieval_threshold": config.retrieval_threshold,
            "embedding_threshold": (
                config.embedding_threshold
                if config.embedding_threshold is not None
                else config.threshold
            ),
            "embedding_retrieval_threshold": (
                config.embedding_retrieval_threshold
                if config.embedding_retrieval_threshold is not None
                else config.retrieval_threshold
            ),
            "max_candidates": config.max_candidates,
            "embedding_top_k": config.embedding_top_k,
        }
    return selected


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
    *,
    terminology_indexes: Mapping[str, Any],
) -> dict[str, list[dict[str, float | int]]]:
    thresholds = (0.25, 0.5, 0.75, 1.0)
    sweep: dict[str, list[dict[str, float | int]]] = {"icd10": [], "rxnorm": []}
    for entity_type, terminology in ((DIAGNOSIS, "icd10"), (MEDICATION, "rxnorm")):
        for threshold in thresholds:
            configs = dict(DEFAULT_TYPE_CONFIGS)
            configs[entity_type] = replace(configs[entity_type], threshold=threshold)
            linker = CandidateSetLinker(indexes=terminology_indexes, configs=configs)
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
