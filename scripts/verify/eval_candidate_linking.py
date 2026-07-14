"""Evaluate alias/embedding candidate linking on seed/dev data.

The embedding paths are deliberately strict at this verification boundary.
Production may fall back to alias retrieval, but an embedding ablation must not
silently report alias metrics when its local model or indexes are unavailable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.assertions import RuleBasedAssertionPredictor  # noqa: E402
from clinical_nlp.evaluation.official_scorer import score_documents  # noqa: E402
from clinical_nlp.extraction import build_default_extractor  # noqa: E402
from clinical_nlp.extraction.metrics import load_gold_records  # noqa: E402
from clinical_nlp.linking import (  # noqa: E402
    CandidateScore,
    CandidateSetLinker,
    evaluate_candidate_linking,
)
from clinical_nlp.linking.candidate_set import DEFAULT_TYPE_CONFIGS, DIAGNOSIS, MEDICATION  # noqa: E402
from clinical_nlp.linking.cross_encoder import (  # noqa: E402
    DEFAULT_CROSS_ENCODER_MODEL_PATH,
    CrossEncoderReranker,
    LocalCrossEncoderScorer,
)
from clinical_nlp.linking.metrics import evaluate_ranking_metrics  # noqa: E402
from clinical_nlp.llm import (  # noqa: E402
    DEFAULT_SMALL_LLM_PATH,
    LLMFixedPoolReranker,
    LLMRerankingError,
    LocalTransformersLLM,
)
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

    def __init__(self, message: str, *, code: str | None = None):
        self.code = code
        super().__init__(message)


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
        default="cuda",
        help="Device for cross-encoder pair scoring.",
    )
    parser.add_argument(
        "--llm-model-path",
        default=str(DEFAULT_SMALL_LLM_PATH),
        help="Local-only US-014 causal-LM checkpoint for fixed-pool reranking.",
    )
    parser.add_argument(
        "--llm-model-name",
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="Provenance name reported for the local US-014 checkpoint.",
    )
    parser.add_argument(
        "--llm-device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Device for the local US-014 reranker.",
    )
    parser.add_argument(
        "--llm-max-input-tokens",
        type=int,
        default=4096,
        help="Maximum document prompt length; never silently truncated.",
    )
    parser.add_argument(
        "--llm-max-new-tokens",
        type=int,
        default=512,
        help="Maximum strict-JSON output length per document.",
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
    if args.llm_max_input_tokens < 1:
        parser.error("--llm-max-input-tokens must be at least 1")
    if args.llm_max_new_tokens < 1:
        parser.error("--llm-max-new-tokens must be at least 1")

    if args.method in {"cross_encoder", "llm_vs_cross_encoder"} and args.allow_alias_fallback:
        _print_setup_error(
            args.method,
            EvaluationSetupError(
                "--allow-alias-fallback is forbidden for strict cross-encoder evaluation"
            ),
            code="cross_encoder_alias_fallback_forbidden",
        )
        return 2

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
    retrieval_method = (
        "combined"
        if args.method in {"cross_encoder", "llm_vs_cross_encoder"}
        else args.method
    )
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

    if args.method in {"cross_encoder", "llm_vs_cross_encoder"} and (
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

    if args.method == "llm_vs_cross_encoder":
        try:
            comparison = _run_llm_cross_encoder_comparison(
                args=args,
                records=records,
                base_entities_by_id=base_entities_by_id,
                pool_linker=linker,
                terminology_indexes=terminology_indexes,
                splits=splits,
            )
        except Exception as exc:  # noqa: BLE001 - controlled evaluation error.
            _print_setup_error(
                args.method,
                exc,
                code=(
                    exc.code
                    if isinstance(exc, EvaluationSetupError) and exc.code
                    else "llm_cross_encoder_comparison_failed"
                ),
            )
            return 2
        print(json.dumps(comparison, ensure_ascii=True, indent=2, sort_keys=True))
        return 0 if comparison["acceptance"]["passed"] else 1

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
        return (
            ("dev",)
            if method in {"cross_encoder", "llm_vs_cross_encoder"}
            else ("seed", "dev")
        )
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


def _run_llm_cross_encoder_comparison(
    *,
    args: argparse.Namespace,
    records: Sequence[Mapping[str, Any]],
    base_entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    pool_linker: CandidateSetLinker,
    terminology_indexes: Mapping[str, Any],
    splits: Sequence[str],
) -> dict[str, Any]:
    """Execute both rerankers over one immutable combined-pool snapshot."""

    llm_path = Path(args.llm_model_path)
    if not llm_path.is_dir():
        raise EvaluationSetupError(
            f"local US-014 LLM directory does not exist: {llm_path}",
            code="us014_llm_artifact_missing",
        )

    fixed_pools = _materialize_fixed_pools(
        records,
        base_entities_by_id,
        pool_linker,
    )
    pool_fingerprint = _fixed_pool_fingerprint(fixed_pools)
    underlying_codes = _fixed_pool_codes(fixed_pools)
    pool_metrics = evaluate_ranking_metrics(records, underlying_codes)

    scorer = LocalCrossEncoderScorer(
        args.cross_encoder_model_path,
        device=args.cross_encoder_device,
        batch_size=args.cross_encoder_batch_size,
        max_length=args.cross_encoder_max_length,
    )
    scorer.preflight_availability()
    cross_load_started = time.perf_counter()
    cross_metadata = scorer.runtime_metadata()
    _synchronize_cuda(args.cross_encoder_device)
    cross_load_ms = (time.perf_counter() - cross_load_started) * 1000.0
    cross_reranker = CrossEncoderReranker(terminology_indexes, scorer)
    (
        cross_predictions,
        cross_ranked,
        cross_latency,
    ) = _link_cross_encoder_fixed_pools(
        records,
        base_entities_by_id,
        fixed_pools=fixed_pools,
        reranker=cross_reranker,
        device=args.cross_encoder_device,
    )

    generator = LocalTransformersLLM(
        llm_path,
        model_name=args.llm_model_name,
        device=args.llm_device,
        max_input_tokens=args.llm_max_input_tokens,
        max_new_tokens=args.llm_max_new_tokens,
    )
    llm_load_started = time.perf_counter()
    generator.load()
    _synchronize_cuda(args.llm_device)
    llm_load_ms = (time.perf_counter() - llm_load_started) * 1000.0
    llm_reranker = LLMFixedPoolReranker(
        generator,
        terminology_indexes,
        max_new_tokens=args.llm_max_new_tokens,
    )
    (
        llm_predictions,
        llm_ranked,
        llm_errors,
        llm_latency,
    ) = _link_llm_fixed_pools(
        records,
        base_entities_by_id,
        fixed_pools=fixed_pools,
        reranker=llm_reranker,
        device=args.llm_device,
    )
    llm_status = llm_reranker.status_report()
    expected_document_calls = sum(
        1
        for pools_by_key in fixed_pools.values()
        if any(bool(pool) for pool in pools_by_key.values())
    )
    expected_reranked_entities = sum(
        1
        for pools_by_key in fixed_pools.values()
        for pool in pools_by_key.values()
        if pool
    )
    observed_workloads = {
        "cross_document_calls": int(cross_latency["document_calls"]),
        "llm_document_calls": int(llm_latency["document_calls"]),
        "llm_attempted_documents": int(llm_status["documents"]["attempted"]),
        "cross_entities": int(cross_latency["entities"]),
        "llm_entities": int(llm_latency["entities"]),
    }
    workload_matches = all(
        observed_workloads[field] == expected_document_calls
        for field in (
            "cross_document_calls",
            "llm_document_calls",
            "llm_attempted_documents",
        )
    ) and all(
        observed_workloads[field] == expected_reranked_entities
        for field in ("cross_entities", "llm_entities")
    )
    if not workload_matches:
        raise EvaluationSetupError(
            "reranker workload mismatch for the fixed pool snapshot: "
            f"expected documents={expected_document_calls}, "
            f"entities={expected_reranked_entities}, observed={observed_workloads}"
        )
    if (
        llm_status["documents"]["generation_failures"]
        and llm_status["validity"]["responses_received"] == 0
    ):
        message = llm_errors[0]["message"] if llm_errors else "unknown failure"
        raise EvaluationSetupError(
            "local LLM generation could not be exercised: " + message
        )

    alias_linker = CandidateSetLinker(indexes=terminology_indexes)
    alias_predictions, alias_ranked = _link_records(
        records,
        base_entities_by_id,
        alias_linker,
    )

    cross_report = _candidate_arm_report(
        records,
        cross_predictions,
        cross_ranked,
    )
    llm_report = _candidate_arm_report(
        records,
        llm_predictions,
        llm_ranked,
    )
    alias_report = _candidate_arm_report(
        records,
        alias_predictions,
        alias_ranked,
    )
    cross_eligible_score = _candidate_eligible_official_score(
        cross_report["official_score_simulator"]
    )
    llm_eligible_score = _candidate_eligible_official_score(
        llm_report["official_score_simulator"]
    )
    alias_eligible_score = _candidate_eligible_official_score(
        alias_report["official_score_simulator"]
    )
    comparison_acceptance = _llm_comparison_acceptance(llm_status, llm_errors)

    return {
        "schema_version": "clinical-nlp-us014-rerank-comparison-v1",
        "status": "completed",
        "requested_method": "llm_vs_cross_encoder",
        "comparison_completed": True,
        "dataset": {
            "root": args.root,
            "splits": list(splits),
            "documents": len(records),
            "linkable_entities": sum(
                len(pools_by_key) for pools_by_key in fixed_pools.values()
            ),
            "official_test_usage": "forbidden",
            "limitation": (
                "tiny internal dev implementation benchmark; not a robust "
                "generalization estimate"
            ),
        },
        "fixed_candidate_pools": {
            "method": "combined",
            "fingerprint_sha256": pool_fingerprint,
            "same_snapshot_objects_supplied_to_both_arms": True,
            "fallback_used": False,
            "expected_document_calls_per_arm": expected_document_calls,
            "expected_nonempty_entity_pools_per_arm": expected_reranked_entities,
            "observed_workloads": observed_workloads,
            "ranking_metrics": pool_metrics,
        },
        "cross_encoder": {
            **cross_report,
            "candidate_eligible_official_score": cross_eligible_score,
            "runtime": {
                **cross_latency,
                "model_load_latency_ms": cross_load_ms,
                "model_preloaded_before_document_timing": True,
                "model": cross_metadata,
            },
            "selection": {
                terminology: {
                    "score_threshold": config.score_threshold,
                    "max_candidates": config.max_candidates,
                }
                for terminology, config in sorted(cross_reranker.configs.items())
            },
        },
        "llm": {
            **llm_report,
            "candidate_eligible_official_score": llm_eligible_score,
            "runtime_and_validity": llm_status,
            "document_rerank_runtime": llm_latency,
            "model_load_latency_ms": llm_load_ms,
            "model_preloaded_before_document_timing": True,
            "invalid_document_errors": llm_errors,
            "model": {
                "model_name": args.llm_model_name,
                "model_path": str(llm_path),
                "parameter_count": generator.parameter_count,
                "local_files_only": True,
                "uses_external_api": False,
                "non_thinking": True,
            },
        },
        "production_alias_reference": {
            **alias_report,
            "candidate_eligible_official_score": alias_eligible_score,
        },
        "decision": {
            "production_candidate_path": "alias",
            "production_reranker": "none",
            "llm_beats_cross_encoder_on_candidate_eligible_score": (
                llm_eligible_score > cross_eligible_score
            ),
            "llm_beats_production_alias": llm_eligible_score > alias_eligible_score,
            "reason": (
                "LLM and cross-encoder remain benchmark-only unless either "
                "beats the same-run alias baseline with acceptable cost."
            ),
            "ensemble": {
                "evaluated": False,
                "reason": "No ensemble was preregistered for this tiny dev set.",
            },
        },
        "acceptance": comparison_acceptance,
    }


def _llm_comparison_acceptance(
    llm_status: Mapping[str, Any],
    errors: Sequence[Mapping[str, Any]],
) -> dict[str, bool]:
    """Require every attempted LLM document to complete and validate."""

    responses = int(llm_status["validity"]["responses_received"])
    schema_valid = int(llm_status["validity"]["schema_valid_responses"])
    attempted = int(llm_status["documents"]["attempted"])
    succeeded = int(llm_status["documents"]["succeeded"])
    generation_failures = int(llm_status["documents"]["generation_failures"])
    integrity_failures = int(
        llm_status["validity"]["batch_id_integrity_failures"]
    ) + int(llm_status["validity"]["candidate_id_integrity_failures"])
    llm_exercised = attempted > 0 and responses > 0
    strict_validity_passed = (
        generation_failures == 0
        and not errors
        and responses == attempted
        and schema_valid == responses
        and succeeded == attempted
    )
    id_integrity_passed = integrity_failures == 0
    return {
        "llm_exercised": llm_exercised,
        "strict_json_schema_validity_passed": strict_validity_passed,
        "id_integrity_passed": id_integrity_passed,
        "same_fixed_pool_fingerprint": True,
        "passed": (
            llm_exercised and strict_validity_passed and id_integrity_passed
        ),
    }


def _materialize_fixed_pools(
    records: Sequence[Mapping[str, Any]],
    entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    pool_linker: CandidateSetLinker,
) -> Mapping[
    str,
    Mapping[EntityKey, tuple[CandidateScore, ...]],
]:
    fixed: dict[str, Mapping[EntityKey, tuple[CandidateScore, ...]]] = {}
    for record in records:
        record_id = str(record["id"])
        if record_id in fixed:
            raise EvaluationSetupError(f"duplicate evaluation record id: {record_id}")
        pools_by_key: dict[EntityKey, tuple[CandidateScore, ...]] = {}
        for entity in entities_by_id[record_id]:
            if entity.get("type") not in {DIAGNOSIS, MEDICATION}:
                continue
            key = _entity_key(entity)
            if key in pools_by_key:
                raise EvaluationSetupError(
                    f"duplicate linkable entity key for {record_id}: {key}"
                )
            pool = tuple(pool_linker.retrieval_pool(entity))
            codes = [candidate.code for candidate in pool]
            if len(codes) != len(set(codes)):
                raise EvaluationSetupError(
                    f"combined pool contains duplicate codes for {record_id}"
                )
            pools_by_key[key] = pool
        fixed[record_id] = MappingProxyType(pools_by_key)
    reasons = _linker_fallback_reasons(pool_linker)
    if reasons:
        raise EvaluationSetupError(
            "fixed combined pools used alias fallback: "
            + "; ".join(f"{key}: {value}" for key, value in sorted(reasons.items()))
        )
    # CandidateScore is frozen and every pool is a tuple; proxy both mapping
    # levels as well so neither arm can mutate the shared evaluation snapshot.
    return MappingProxyType(fixed)


def _fixed_pool_codes(
    fixed_pools: Mapping[str, Mapping[EntityKey, Sequence[CandidateScore]]],
) -> dict[str, dict[EntityKey, list[str]]]:
    return {
        record_id: {
            key: [candidate.code for candidate in pool]
            for key, pool in pools.items()
        }
        for record_id, pools in fixed_pools.items()
    }


def _fixed_pool_fingerprint(
    fixed_pools: Mapping[str, Mapping[EntityKey, Sequence[CandidateScore]]],
) -> str:
    rows = []
    for record_id in sorted(fixed_pools):
        for key in sorted(fixed_pools[record_id]):
            rows.append(
                {
                    "record_id": record_id,
                    "entity_key": list(key),
                    "candidates": [
                        {
                            "code": candidate.code,
                            "score": candidate.score,
                            "terminology": candidate.terminology,
                            "evidence": candidate.evidence,
                        }
                        for candidate in fixed_pools[record_id][key]
                    ],
                }
            )
    serialized = json.dumps(
        rows,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _link_cross_encoder_fixed_pools(
    records: Sequence[Mapping[str, Any]],
    entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    fixed_pools: Mapping[str, Mapping[EntityKey, tuple[CandidateScore, ...]]],
    reranker: CrossEncoderReranker,
    device: str,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, dict[EntityKey, list[str]]],
    dict[str, Any],
]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    ranked_by_id: dict[str, dict[EntityKey, list[str]]] = {}
    latencies_ms: list[float] = []
    entity_count = 0
    _reset_cuda_peak(device)
    for record in records:
        record_id = str(record["id"])
        raw_text = str(record["text"])
        linked: list[dict[str, Any]] = []
        ranked_by_id[record_id] = {}
        has_work = any(bool(pool) for pool in fixed_pools[record_id].values())
        if has_work:
            _synchronize_cuda(device)
            started = time.perf_counter()
        for entity in entities_by_id[record_id]:
            updated = dict(entity)
            key = _entity_key(entity)
            pool = fixed_pools[record_id].get(key)
            if pool is not None:
                if pool:
                    entity_count += 1
                ranked = reranker.rank(raw_text, entity, pool)
                terminology = reranker.terminology_indexes[
                    pool[0].terminology
                ].terminology if pool else (
                    "icd10" if entity.get("type") == DIAGNOSIS else "rxnorm"
                )
                selection = reranker.configs[terminology]
                selected = [
                    item.code
                    for item in ranked
                    if item.relevance_score >= selection.score_threshold
                ][: selection.max_candidates]
                if not set(selected) <= {candidate.code for candidate in pool}:
                    raise AssertionError("cross encoder selected outside fixed pool")
                updated["candidates"] = selected
                ranked_by_id[record_id][key] = [item.code for item in ranked]
            linked.append(updated)
        if has_work:
            _synchronize_cuda(device)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
        validate_file_payload(linked, raw_text=raw_text)
        predictions[record_id] = linked
    total_ms = sum(latencies_ms)
    return predictions, ranked_by_id, {
        "document_calls": len(latencies_ms),
        "entities": entity_count,
        "latency_p50_ms": statistics.median(latencies_ms) if latencies_ms else 0.0,
        "latency_p95_ms": _nearest_rank(latencies_ms, 0.95),
        "latency_total_ms": total_ms,
        "documents_per_minute": _safe_rate(len(latencies_ms) * 60000.0, total_ms),
        "entities_per_second": _safe_rate(entity_count * 1000.0, total_ms),
        "peak_vram_bytes": _cuda_peak_allocated(device),
        "oom_occurrences": 0,
    }


def _link_llm_fixed_pools(
    records: Sequence[Mapping[str, Any]],
    entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    fixed_pools: Mapping[str, Mapping[EntityKey, tuple[CandidateScore, ...]]],
    reranker: LLMFixedPoolReranker,
    device: str,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, dict[EntityKey, list[str]]],
    list[dict[str, str]],
    dict[str, Any],
]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    ranked_by_id: dict[str, dict[EntityKey, list[str]]] = {}
    errors: list[dict[str, str]] = []
    latencies_ms: list[float] = []
    entity_count = 0
    oom_occurrences = 0
    _reset_cuda_peak(device)
    for record in records:
        record_id = str(record["id"])
        raw_text = str(record["text"])
        pools = fixed_pools[record_id]
        entity_by_key = {
            _entity_key(entity): entity for entity in entities_by_id[record_id]
        }
        request = tuple(
            (entity_by_key[key], pool) for key, pool in sorted(pools.items())
        )
        has_work = any(bool(pool) for pool in pools.values())
        entity_count += sum(1 for pool in pools.values() if pool)
        if has_work:
            _synchronize_cuda(device)
            started = time.perf_counter()
        try:
            result = reranker.rerank_document(raw_text, request)
            selected_by_key = result.selected_codes_by_key()
            ranked_by_id[record_id] = result.ranked_codes_by_key()
        except Exception as exc:  # invalid response is penalized with empty output.
            if "out of memory" in str(exc).casefold():
                oom_occurrences += 1
            code = (
                exc.code
                if isinstance(exc, LLMRerankingError) and hasattr(exc, "code")
                else "generation_error"
            )
            errors.append(
                {
                    "record_id": record_id,
                    "code": str(code),
                    "message": f"{type(exc).__name__}: {exc}",
                    "metric_action": "empty_candidates_for_entire_document",
                }
            )
            selected_by_key = {key: [] for key in pools}
            ranked_by_id[record_id] = {key: [] for key in pools}
        finally:
            if has_work:
                _synchronize_cuda(device)
                latencies_ms.append((time.perf_counter() - started) * 1000.0)

        linked: list[dict[str, Any]] = []
        for entity in entities_by_id[record_id]:
            updated = dict(entity)
            key = _entity_key(entity)
            if key in pools:
                updated["candidates"] = list(selected_by_key.get(key, []))
            linked.append(updated)
        validate_file_payload(linked, raw_text=raw_text)
        predictions[record_id] = linked
    total_ms = sum(latencies_ms)
    status_reporter = getattr(reranker, "status_report", None)
    reranker_status = status_reporter() if callable(status_reporter) else {}
    core_peak_vram = int(
        reranker_status.get("runtime", {}).get("peak_vram_bytes", 0)
    )
    return predictions, ranked_by_id, errors, {
        "document_calls": len(latencies_ms),
        "entities": entity_count,
        "latency_p50_ms": statistics.median(latencies_ms) if latencies_ms else 0.0,
        "latency_p95_ms": _nearest_rank(latencies_ms, 0.95),
        "latency_total_ms": total_ms,
        "documents_per_minute": _safe_rate(
            len(latencies_ms) * 60000.0, total_ms
        ),
        "entities_per_second": _safe_rate(entity_count * 1000.0, total_ms),
        # LocalTransformersLLM resets Torch peak stats for each call.  Its
        # accumulated status therefore owns the across-document maximum; the
        # direct reading remains useful for alternative generator fixtures.
        "peak_vram_bytes": max(_cuda_peak_allocated(device), core_peak_vram),
        "oom_occurrences": oom_occurrences,
        "scope": (
            "full document rerank call including prompt construction, local "
            "generation, strict parsing, validation, and candidate mapping; "
            "model load excluded"
        ),
    }


def _candidate_arm_report(
    records: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    rankings: Mapping[str, Mapping[EntityKey, Sequence[str]]],
) -> dict[str, Any]:
    diagnostics = evaluate_candidate_linking(records, predictions, rankings)
    return {
        "official_score_simulator": _official_candidates_report(
            records, predictions
        ),
        "candidate_eligible_set_jaccard": diagnostics["candidate_set_jaccard"],
        "per_terminology": diagnostics["per_terminology"],
        "ranking_metrics": evaluate_ranking_metrics(records, rankings),
        "mismatches": diagnostics["mismatches"],
    }


def _candidate_eligible_official_score(report: Mapping[str, Any]) -> float:
    weighted_sum = 0.0
    weight = 0.0
    for entity_type in (DIAGNOSIS, MEDICATION):
        row = report["per_type"][entity_type]
        row_weight = float(row["candidate_weight"])
        weighted_sum += float(row["candidates_score"]) * row_weight
        weight += row_weight
    return _safe_rate(weighted_sum, weight)


def _synchronize_cuda(device: str) -> None:
    if device != "cuda":
        return
    import torch  # noqa: PLC0415

    torch.cuda.synchronize()


def _reset_cuda_peak(device: str) -> None:
    if device != "cuda":
        return
    import torch  # noqa: PLC0415

    torch.cuda.reset_peak_memory_stats()


def _cuda_peak_allocated(device: str) -> int:
    if device != "cuda":
        return 0
    import torch  # noqa: PLC0415

    return int(torch.cuda.max_memory_allocated())


def _nearest_rank(values: Sequence[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _safe_rate(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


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
