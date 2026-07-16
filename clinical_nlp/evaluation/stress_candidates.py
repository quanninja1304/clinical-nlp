"""Reusable candidate-only stress evaluation over frozen gold spans.

This module contains no CLI behavior and never reads public test data.  Callers
provide already-loaded stress records plus copies of the gold-span entities
whose candidate lists have been cleared.  Optional neural components can be
injected for fast unit tests; default construction is strict-offline.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from clinical_nlp.evaluation.official_scorer import score_documents
from clinical_nlp.linking.candidate_set import (
    ALIAS_METHOD,
    COMBINED_METHOD,
    EMBEDDING_METHOD,
    DIAGNOSIS,
    MEDICATION,
    CandidateScore,
    CandidateSetLinker,
)
from clinical_nlp.linking.cross_encoder import (
    DEFAULT_CROSS_ENCODER_MODEL_PATH,
    CrossEncoderReranker,
    LocalCrossEncoderScorer,
    PairScorer,
)
from clinical_nlp.linking.embedding import (
    DEFAULT_EMBEDDING_INDEX_DIR,
    DEFAULT_EMBEDDING_MODEL_PATH,
    EMBEDDING_INDEX_FILENAMES,
    TransformerTextEncoder,
    load_embedding_indexes,
)
from clinical_nlp.linking.metrics import (
    evaluate_candidate_linking,
    evaluate_ranking_metrics,
)
from clinical_nlp.llm import (
    DEFAULT_SMALL_LLM_PATH,
    LLMAdapterError,
    LLMFixedPoolReranker,
    LLMGenerator,
    LLMRerankingResponseError,
    LocalTransformersLLM,
)
from clinical_nlp.terminology import (
    ICD10,
    RXNORM,
    TerminologyIndex,
    build_default_terminology_indexes,
)
from clinical_nlp.validation.official_schema import validate_file_payload


EntityKey = tuple[int, int, str]
FixedPools = Mapping[
    str,
    Mapping[EntityKey, tuple[CandidateScore, ...]],
]

ALIAS_ARM = "alias"
EMBEDDING_ARM = "embedding"
COMBINED_ARM = "combined"
CROSS_ENCODER_ARM = "cross_encoder"
LLM_ARM = "llm"
STRESS_ARMS = (
    ALIAS_ARM,
    EMBEDDING_ARM,
    COMBINED_ARM,
    CROSS_ENCODER_ARM,
    LLM_ARM,
)

TYPE_TO_TERMINOLOGY = {
    DIAGNOSIS: ICD10,
    MEDICATION: RXNORM,
}


class StressCandidateEvaluationError(RuntimeError):
    """Base error for invalid stress inputs or orchestration."""


class StressCandidateInputError(StressCandidateEvaluationError, ValueError):
    """Raised when gold/base records violate the candidate-only contract."""


class StrictArmError(StressCandidateEvaluationError):
    """Raised when an exercised arm falls back or violates its contract."""


def evaluate_candidate_stress(
    records: Sequence[Mapping[str, Any]],
    base_entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    terminology_indexes: Mapping[str, TerminologyIndex] | None = None,
    terminology_root: str | Path = "data/terminology/minimal",
    methods: Sequence[str] = STRESS_ARMS,
    alias_linker: CandidateSetLinker | None = None,
    embedding_linker: CandidateSetLinker | None = None,
    combined_linker: CandidateSetLinker | None = None,
    cross_reranker: CrossEncoderReranker | None = None,
    cross_scorer: PairScorer | None = None,
    llm_reranker: LLMFixedPoolReranker | None = None,
    llm_generator: LLMGenerator | None = None,
    embedding_model_path: str | Path = DEFAULT_EMBEDDING_MODEL_PATH,
    embedding_index_root: str | Path = DEFAULT_EMBEDDING_INDEX_DIR,
    cross_encoder_model_path: str | Path = DEFAULT_CROSS_ENCODER_MODEL_PATH,
    llm_model_path: str | Path = DEFAULT_SMALL_LLM_PATH,
    llm_model_name: str = "Qwen/Qwen3-4B-Instruct-2507",
    embedding_device: str = "cpu",
    cross_encoder_device: str = "cpu",
    llm_device: str = "cuda",
    batch_size: int = 32,
    require_both_terminologies: bool = True,
) -> dict[str, Any]:
    """Evaluate requested candidate arms without extraction or silent fallback.

    Missing optional artifact paths produce structured ``skipped`` arms.
    Existing-but-invalid artifacts, implicit alias fallback, model errors, and
    contract violations produce ``failed`` arms.  Invalid LLM response documents
    are retained as a completed, validity-failing arm and receive empty candidate
    sets/rankings rather than another method's predictions.
    """

    requested = _validated_methods(methods)
    if batch_size < 1:
        raise StressCandidateInputError("batch_size must be positive")
    indexes = dict(
        terminology_indexes
        or build_default_terminology_indexes(terminology_root)
    )
    validated_records = validate_candidate_stress_inputs(
        records,
        base_entities_by_id,
        indexes,
        require_both_terminologies=require_both_terminologies,
    )
    dataset_fingerprint = _stress_records_fingerprint(validated_records)
    arms: dict[str, dict[str, Any]] = {
        arm: _skipped_arm("not_requested", "arm was not requested")
        for arm in STRESS_ARMS
    }

    baseline = alias_linker or CandidateSetLinker(
        indexes=indexes,
        method=ALIAS_METHOD,
    )
    if ALIAS_ARM in requested:
        arms[ALIAS_ARM] = _evaluate_linker_arm(
            ALIAS_ARM,
            validated_records,
            base_entities_by_id,
            baseline,
            device="cpu",
        )

    needs_combined = bool(
        requested & {COMBINED_ARM, CROSS_ENCODER_ARM, LLM_ARM}
    )
    needs_embedding = EMBEDDING_ARM in requested
    neural_setup_error: Exception | None = None
    neural_skip: tuple[str, str] | None = None
    if (needs_embedding and embedding_linker is None) or (
        needs_combined and combined_linker is None
    ):
        try:
            embedding_linker, combined_linker = _resolve_neural_linkers(
                indexes,
                embedding_linker=embedding_linker,
                combined_linker=combined_linker,
                model_path=Path(embedding_model_path),
                index_root=Path(embedding_index_root),
                device=embedding_device,
                batch_size=batch_size,
            )
        except _OptionalArtifactMissing as error:
            neural_skip = (error.code, str(error))
        except Exception as error:  # existing but unusable artifacts are failures.
            neural_setup_error = error

    if EMBEDDING_ARM in requested:
        if neural_skip is not None and embedding_linker is None:
            arms[EMBEDDING_ARM] = _skipped_arm(*neural_skip)
        elif neural_setup_error is not None and embedding_linker is None:
            arms[EMBEDDING_ARM] = _failed_arm(
                "embedding_setup_failed", neural_setup_error
            )
        elif embedding_linker is None:
            arms[EMBEDDING_ARM] = _failed_arm(
                "embedding_setup_failed",
                StrictArmError("embedding linker was not constructed"),
            )
        else:
            arms[EMBEDDING_ARM] = _evaluate_linker_arm(
                EMBEDDING_ARM,
                validated_records,
                base_entities_by_id,
                embedding_linker,
                device=embedding_device,
            )

    fixed_pools: FixedPools | None = None
    fixed_pool_error: Exception | None = None
    combined_preflight_missing = neural_skip is not None and combined_linker is None
    if needs_combined:
        if combined_preflight_missing:
            if COMBINED_ARM in requested:
                arms[COMBINED_ARM] = _skipped_arm(*neural_skip)  # type: ignore[arg-type]
        elif neural_setup_error is not None and combined_linker is None:
            if COMBINED_ARM in requested:
                arms[COMBINED_ARM] = _failed_arm(
                    "combined_setup_failed", neural_setup_error
                )
            fixed_pool_error = neural_setup_error
        elif combined_linker is None:
            missing = StrictArmError("combined linker was not constructed")
            if COMBINED_ARM in requested:
                arms[COMBINED_ARM] = _failed_arm("combined_setup_failed", missing)
            fixed_pool_error = missing
        else:
            try:
                _preload_linker(combined_linker)
                fixed_pools = materialize_fixed_combined_pools(
                    validated_records,
                    base_entities_by_id,
                    combined_linker,
                    indexes,
                )
            except Exception as error:
                fixed_pool_error = error
            if fixed_pool_error is None and fixed_pools is not None:
                if COMBINED_ARM in requested:
                    arms[COMBINED_ARM] = _evaluate_linker_arm(
                        COMBINED_ARM,
                        validated_records,
                        base_entities_by_id,
                        combined_linker,
                        device=embedding_device,
                        rankings_override=_fixed_pool_codes(fixed_pools),
                    )
            elif COMBINED_ARM in requested:
                arms[COMBINED_ARM] = _failed_arm(
                    "combined_pool_failed",
                    fixed_pool_error or StrictArmError("unknown combined error"),
                )

    if CROSS_ENCODER_ARM in requested:
        arms[CROSS_ENCODER_ARM] = _evaluate_cross_arm_or_dependency(
            validated_records,
            base_entities_by_id,
            indexes,
            fixed_pools=fixed_pools,
            combined_preflight_missing=combined_preflight_missing,
            combined_error=fixed_pool_error,
            reranker=cross_reranker,
            scorer=cross_scorer,
            model_path=Path(cross_encoder_model_path),
            device=cross_encoder_device,
            batch_size=batch_size,
        )

    if LLM_ARM in requested:
        arms[LLM_ARM] = _evaluate_llm_arm_or_dependency(
            validated_records,
            base_entities_by_id,
            indexes,
            fixed_pools=fixed_pools,
            combined_preflight_missing=combined_preflight_missing,
            combined_error=fixed_pool_error,
            reranker=llm_reranker,
            generator=llm_generator,
            model_path=Path(llm_model_path),
            model_name=llm_model_name,
            device=llm_device,
        )

    requested_order = tuple(arm for arm in STRESS_ARMS if arm in requested)
    requested_reports = [arms[arm] for arm in requested_order]
    failed = [arm for arm in requested_order if arms[arm]["status"] == "failed"]
    skipped = [arm for arm in requested_order if arms[arm]["status"] == "skipped"]
    invalid = [
        arm
        for arm in requested_order
        if arms[arm]["status"] == "completed"
        and not arms[arm]["acceptance"]["passed"]
    ]
    status = "failed" if failed else ("partial" if skipped or invalid else "completed")
    return {
        "schema_version": "clinical-nlp-candidate-stress-eval-v1",
        "status": status,
        "candidate_only": True,
        "dataset": {
            "documents": len(validated_records),
            "linkable_entities": sum(
                1
                for record in validated_records
                for entity in record["entities"]
                if entity["type"] in TYPE_TO_TERMINOLOGY
            ),
            "fingerprint_sha256": dataset_fingerprint,
            "public_input_zip_used": False,
            "used_for_training": False,
            "used_for_tuning": False,
        },
        "requested_arms": list(requested_order),
        "arms": arms,
        "fixed_combined_pool": (
            {
                "available": True,
                "fingerprint_sha256": fixed_pool_fingerprint(fixed_pools),
                "immutable": True,
                "same_snapshot_for_cross_and_llm": True,
                "ranking_metrics": evaluate_ranking_metrics(
                    validated_records, _fixed_pool_codes(fixed_pools)
                ),
            }
            if fixed_pools is not None
            else {
                "available": False,
                "fingerprint_sha256": None,
                "immutable": False,
                "same_snapshot_for_cross_and_llm": False,
                "ranking_metrics": None,
            }
        ),
        "acceptance": {
            "requested_arms_completed": not failed and not skipped,
            "all_completed_arms_valid": not invalid,
            "failed_arms": failed,
            "skipped_arms": skipped,
            "invalid_completed_arms": invalid,
            "passed": not failed and not skipped and not invalid,
            "note": (
                "This frozen stress result is diagnostic only and must not be "
                "used to tune thresholds, prompts, or model selection."
            ),
        },
        "arm_count": len(requested_reports),
    }


def validate_candidate_stress_inputs(
    records: Sequence[Mapping[str, Any]],
    base_entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    terminology_indexes: Mapping[str, TerminologyIndex],
    *,
    require_both_terminologies: bool = True,
) -> tuple[Mapping[str, Any], ...]:
    """Validate frozen gold candidates and leakage-safe gold-span inputs."""

    rows = tuple(records)
    if not rows:
        raise StressCandidateInputError("stress evaluation requires records")
    expected_ids: set[str] = set()
    observed_terminologies: set[str] = set()
    for record in rows:
        record_id = str(record.get("id", ""))
        text = record.get("text")
        entities = record.get("entities")
        if not record_id or not isinstance(text, str) or not isinstance(entities, list):
            raise StressCandidateInputError(
                "every stress record requires nonempty id, text, and entity list"
            )
        if record_id in expected_ids:
            raise StressCandidateInputError(f"duplicate stress record id: {record_id}")
        expected_ids.add(record_id)
        validate_file_payload(entities, raw_text=text, path=f"gold[{record_id}]")
        base_entities = list(base_entities_by_id.get(record_id, ()))
        validate_file_payload(
            base_entities,
            raw_text=text,
            path=f"base[{record_id}]",
        )
        gold_by_key = _unique_linkable_entities(entities, record_id, "gold")
        base_by_key = _unique_linkable_entities(base_entities, record_id, "base")
        if set(gold_by_key) != set(base_by_key):
            raise StressCandidateInputError(
                f"gold/base linkable entity keys differ for {record_id}"
            )
        for key, gold in gold_by_key.items():
            base = base_by_key[key]
            if gold["text"] != base["text"]:
                raise StressCandidateInputError(
                    f"gold/base text differs for {record_id} {key}"
                )
            if base.get("candidates"):
                raise StressCandidateInputError(
                    f"base candidate list must be empty for {record_id} {key}"
                )
            codes = tuple(str(code) for code in gold.get("candidates", ()))
            if not codes or len(codes) != len(set(codes)):
                raise StressCandidateInputError(
                    f"gold candidates must be nonempty and unique for {record_id} {key}"
                )
            terminology = TYPE_TO_TERMINOLOGY[key[2]]
            index = terminology_indexes.get(terminology)
            if index is None:
                raise StressCandidateInputError(
                    f"terminology index is missing: {terminology}"
                )
            unknown = sorted(set(codes) - set(index.terms_by_code))
            if unknown:
                raise StressCandidateInputError(
                    f"gold codes absent from {terminology} for {record_id}: {unknown}"
                )
            observed_terminologies.add(terminology)
    actual_ids = set(map(str, base_entities_by_id))
    if actual_ids != expected_ids:
        raise StressCandidateInputError(
            "base entity document ids must exactly match stress record ids"
        )
    if require_both_terminologies and observed_terminologies != {ICD10, RXNORM}:
        raise StressCandidateInputError(
            "stress set must contain at least one ICD-10 and one RxNorm gold entity"
        )
    return rows


def materialize_fixed_combined_pools(
    records: Sequence[Mapping[str, Any]],
    base_entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    combined_linker: CandidateSetLinker,
    terminology_indexes: Mapping[str, TerminologyIndex],
) -> FixedPools:
    """Build one deeply immutable combined-pool snapshot for both rerankers."""

    _assert_linker_strict(combined_linker, COMBINED_METHOD, require_exercised=False)
    snapshot: dict[str, Mapping[EntityKey, tuple[CandidateScore, ...]]] = {}
    for record in records:
        record_id = str(record["id"])
        pools: dict[EntityKey, tuple[CandidateScore, ...]] = {}
        for entity in base_entities_by_id[record_id]:
            entity_type = str(entity.get("type", ""))
            terminology = TYPE_TO_TERMINOLOGY.get(entity_type)
            if terminology is None:
                continue
            key = _entity_key(entity)
            if key in pools:
                raise StrictArmError(
                    f"duplicate entity key while materializing {record_id}: {key}"
                )
            pool = tuple(combined_linker.retrieval_pool(entity))
            _validate_pool(pool, terminology, terminology_indexes[terminology])
            pools[key] = pool
        snapshot[record_id] = MappingProxyType(pools)
    _assert_linker_strict(combined_linker, COMBINED_METHOD, require_exercised=True)
    return MappingProxyType(snapshot)


def fixed_pool_fingerprint(fixed_pools: FixedPools) -> str:
    """Hash candidate order, scores, terminology, and evidence canonically."""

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
    encoded = json.dumps(
        rows,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def candidate_arm_metrics(
    records: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    rankings: Mapping[str, Mapping[EntityKey, Sequence[str]]],
) -> dict[str, Any]:
    """Return official and diagnostic candidate metrics without empty-type inflation."""

    diagnostics = evaluate_candidate_linking(records, predictions, rankings)
    gold_eligible = {
        str(record["id"]): [
            entity
            for entity in record.get("entities", ())
            if entity.get("type") in TYPE_TO_TERMINOLOGY
        ]
        for record in records
    }
    predicted_eligible = {
        record_id: [
            entity
            for entity in predictions.get(record_id, ())
            if entity.get("type") in TYPE_TO_TERMINOLOGY
        ]
        for record_id in gold_eligible
    }
    official = score_documents(gold_eligible, predicted_eligible).to_dict()
    fields = ("candidates_score", "candidate_weight", "items")
    official_candidates = {
        "component": "candidates_score",
        "scope": "candidate_eligible_entities_only",
        "overall": {field: official[field] for field in fields},
        "per_type": {
            entity_type: {
                field: official["per_type"][entity_type][field]
                for field in fields
            }
            for entity_type in (DIAGNOSIS, MEDICATION)
        },
    }
    return {
        "official_score_simulator": official_candidates,
        "candidate_eligible_official_score": official["candidates_score"],
        "candidate_set_jaccard": diagnostics["candidate_set_jaccard"],
        "retrieval_pool_recall": diagnostics["retrieval_pool_recall"],
        "per_terminology": diagnostics["per_terminology"],
        "ranking_metrics": evaluate_ranking_metrics(records, rankings),
        "candidate_set_size": diagnostics["candidate_set_size"],
        "mismatches": diagnostics["mismatches"],
        "missing_predictions": diagnostics["missing_predictions"],
        "extra_predictions": diagnostics["extra_predictions"],
    }


class _OptionalArtifactMissing(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _resolve_neural_linkers(
    indexes: Mapping[str, TerminologyIndex],
    *,
    embedding_linker: CandidateSetLinker | None,
    combined_linker: CandidateSetLinker | None,
    model_path: Path,
    index_root: Path,
    device: str,
    batch_size: int,
) -> tuple[CandidateSetLinker, CandidateSetLinker]:
    source = embedding_linker or combined_linker
    if source is not None:
        embedding_indexes = getattr(source, "embedding_indexes", None)
        encoder = getattr(source, "embedding_encoder", None)
        if not embedding_indexes or encoder is None:
            raise StrictArmError(
                "injected neural linker lacks embedding indexes or encoder"
            )
    else:
        missing = _missing_embedding_artifacts(model_path, index_root)
        if missing:
            raise _OptionalArtifactMissing(
                "embedding_artifact_missing",
                "strict embedding artifact(s) missing: " + ", ".join(missing),
            )
        embedding_indexes = load_embedding_indexes(
            index_root,
            require_all=True,
            terminology_indexes=indexes,
        )
        encoder = TransformerTextEncoder(
            model_path,
            device=device,
            batch_size=batch_size,
        )
        runtime = getattr(encoder, "runtime_metadata", None)
        if callable(runtime):
            runtime()
    embedding_linker = embedding_linker or CandidateSetLinker(
        indexes=indexes,
        method=EMBEDDING_METHOD,
        embedding_indexes=embedding_indexes,
        embedding_encoder=encoder,
    )
    combined_linker = combined_linker or CandidateSetLinker(
        indexes=indexes,
        method=COMBINED_METHOD,
        embedding_indexes=embedding_indexes,
        embedding_encoder=encoder,
    )
    return embedding_linker, combined_linker


def _evaluate_linker_arm(
    arm: str,
    records: Sequence[Mapping[str, Any]],
    base_entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    linker: CandidateSetLinker,
    *,
    device: str,
    rankings_override: Mapping[str, Mapping[EntityKey, Sequence[str]]] | None = None,
) -> dict[str, Any]:
    expected = {
        ALIAS_ARM: ALIAS_METHOD,
        EMBEDDING_ARM: EMBEDDING_METHOD,
        COMBINED_ARM: COMBINED_METHOD,
    }[arm]
    try:
        _assert_linker_strict(linker, expected, require_exercised=False)
        _preload_linker(linker)
        _reset_cuda_peak(device)
        predictions: dict[str, list[dict[str, Any]]] = {}
        rankings: dict[str, dict[EntityKey, list[str]]] = {}
        latencies: list[float] = []
        entity_count = 0
        for record in records:
            record_id = str(record["id"])
            text = str(record["text"])
            entities = list(base_entities_by_id[record_id])
            linkable = [
                entity for entity in entities if entity.get("type") in TYPE_TO_TERMINOLOGY
            ]
            if linkable:
                _sync_cuda(device)
                started = time.perf_counter()
                predictions[record_id] = linker.link(text, entities)
                _sync_cuda(device)
                latencies.append((time.perf_counter() - started) * 1000.0)
                entity_count += len(linkable)
            else:
                predictions[record_id] = linker.link(text, entities)
            rankings[record_id] = {
                _entity_key(entity): [
                    candidate.code for candidate in linker.retrieval_pool(entity)
                ]
                for entity in linkable
            }
        _assert_linker_strict(linker, expected, require_exercised=True)
        effective_rankings = rankings_override or rankings
        metrics = candidate_arm_metrics(records, predictions, effective_rankings)
        runtime = _runtime_summary(latencies, entity_count, device)
        return _completed_arm(metrics, runtime=runtime)
    except Exception as error:
        return _failed_arm(f"{arm}_execution_failed", error)


def _evaluate_cross_arm_or_dependency(
    records: Sequence[Mapping[str, Any]],
    base_entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    indexes: Mapping[str, TerminologyIndex],
    *,
    fixed_pools: FixedPools | None,
    combined_preflight_missing: bool,
    combined_error: Exception | None,
    reranker: CrossEncoderReranker | None,
    scorer: PairScorer | None,
    model_path: Path,
    device: str,
    batch_size: int,
) -> dict[str, Any]:
    dependency = _rerank_dependency_status(
        fixed_pools, combined_preflight_missing, combined_error
    )
    if dependency is not None:
        return dependency
    assert fixed_pools is not None
    if reranker is not None and scorer is not None:
        return _failed_arm(
            "cross_encoder_setup_failed",
            StressCandidateInputError("provide cross_reranker or cross_scorer, not both"),
        )
    if reranker is None:
        if scorer is None:
            if not model_path.is_dir():
                return _skipped_arm(
                    "cross_encoder_checkpoint_missing",
                    f"local cross-encoder directory does not exist: {model_path}",
                )
            scorer = LocalCrossEncoderScorer(
                model_path,
                device=device,
                batch_size=batch_size,
            )
        reranker = CrossEncoderReranker(indexes, scorer)
    try:
        runtime_metadata = _preload_cross(reranker)
        predictions, rankings, runtime = _evaluate_cross_fixed(
            records,
            base_entities_by_id,
            fixed_pools,
            reranker,
            device=device,
        )
        metrics = candidate_arm_metrics(records, predictions, rankings)
        return _completed_arm(
            metrics,
            runtime=runtime,
            details={"model": runtime_metadata},
        )
    except Exception as error:
        return _failed_arm("cross_encoder_execution_failed", error)


def _evaluate_llm_arm_or_dependency(
    records: Sequence[Mapping[str, Any]],
    base_entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    indexes: Mapping[str, TerminologyIndex],
    *,
    fixed_pools: FixedPools | None,
    combined_preflight_missing: bool,
    combined_error: Exception | None,
    reranker: LLMFixedPoolReranker | None,
    generator: LLMGenerator | None,
    model_path: Path,
    model_name: str,
    device: str,
) -> dict[str, Any]:
    dependency = _rerank_dependency_status(
        fixed_pools, combined_preflight_missing, combined_error
    )
    if dependency is not None:
        return dependency
    assert fixed_pools is not None
    if reranker is not None and generator is not None:
        return _failed_arm(
            "llm_setup_failed",
            StressCandidateInputError("provide llm_reranker or llm_generator, not both"),
        )
    if reranker is None:
        if generator is None:
            if not model_path.is_dir():
                return _skipped_arm(
                    "llm_model_missing",
                    f"local LLM directory does not exist: {model_path}",
                )
            generator = LocalTransformersLLM(
                model_path,
                model_name=model_name,
                device=device,
            )
        reranker = LLMFixedPoolReranker(generator, indexes)
    try:
        _preload_llm(reranker)
    except Exception as error:
        return _failed_arm("llm_model_load_failed", error)
    try:
        predictions, rankings, errors, runtime = _evaluate_llm_fixed(
            records,
            base_entities_by_id,
            fixed_pools,
            reranker,
            device=device,
        )
        metrics = candidate_arm_metrics(records, predictions, rankings)
        status = reranker.status_report()
        attempted = int(status["documents"]["attempted"])
        valid = int(status["documents"]["succeeded"])
        validity_passed = (
            attempted > 0
            and valid == attempted
            and not errors
            and int(status["documents"]["generation_failures"]) == 0
        )
        return _completed_arm(
            metrics,
            runtime=runtime,
            details={
                "runtime_and_validity": status,
                "invalid_document_errors": errors,
                "invalid_document_metric_action": (
                    "empty candidates and empty ranking for the entire document"
                ),
            },
            acceptance_passed=validity_passed,
        )
    except Exception as error:
        return _failed_arm("llm_execution_failed", error)


def _evaluate_cross_fixed(
    records: Sequence[Mapping[str, Any]],
    base_entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    fixed_pools: FixedPools,
    reranker: CrossEncoderReranker,
    *,
    device: str,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, dict[EntityKey, list[str]]],
    dict[str, Any],
]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    rankings: dict[str, dict[EntityKey, list[str]]] = {}
    latencies: list[float] = []
    entity_count = 0
    _reset_cuda_peak(device)
    for record in records:
        record_id = str(record["id"])
        text = str(record["text"])
        pools = fixed_pools[record_id]
        has_work = any(bool(pool) for pool in pools.values())
        if has_work:
            _sync_cuda(device)
            started = time.perf_counter()
        linked = []
        rankings[record_id] = {}
        for entity in base_entities_by_id[record_id]:
            updated = dict(entity)
            key = _entity_key(entity)
            if key in pools:
                pool = pools[key]
                if pool:
                    entity_count += 1
                ranked = reranker.rank(text, entity, pool)
                terminology = TYPE_TO_TERMINOLOGY[str(entity["type"])]
                selection = reranker.configs[terminology]
                selected = [
                    item.code
                    for item in ranked
                    if item.relevance_score >= selection.score_threshold
                ][: selection.max_candidates]
                if not set(selected) <= {candidate.code for candidate in pool}:
                    raise StrictArmError("cross-encoder selected outside fixed pool")
                updated["candidates"] = selected
                rankings[record_id][key] = [item.code for item in ranked]
            linked.append(updated)
        if has_work:
            _sync_cuda(device)
            latencies.append((time.perf_counter() - started) * 1000.0)
        validate_file_payload(linked, raw_text=text)
        predictions[record_id] = linked
    return predictions, rankings, _runtime_summary(latencies, entity_count, device)


def _evaluate_llm_fixed(
    records: Sequence[Mapping[str, Any]],
    base_entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    fixed_pools: FixedPools,
    reranker: LLMFixedPoolReranker,
    *,
    device: str,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, dict[EntityKey, list[str]]],
    list[dict[str, str]],
    dict[str, Any],
]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    rankings: dict[str, dict[EntityKey, list[str]]] = {}
    errors: list[dict[str, str]] = []
    latencies: list[float] = []
    entity_count = 0
    oom = 0
    _reset_cuda_peak(device)
    for record in records:
        record_id = str(record["id"])
        text = str(record["text"])
        pools = fixed_pools[record_id]
        entities = {
            _entity_key(entity): entity for entity in base_entities_by_id[record_id]
        }
        request = tuple((entities[key], pool) for key, pool in sorted(pools.items()))
        has_work = any(bool(pool) for pool in pools.values())
        entity_count += sum(1 for pool in pools.values() if pool)
        if has_work:
            _sync_cuda(device)
            started = time.perf_counter()
        try:
            result = reranker.rerank_document(text, request)
            selected = result.selected_codes_by_key()
            rankings[record_id] = result.ranked_codes_by_key()
        except (LLMRerankingResponseError, LLMAdapterError) as error:
            if "out of memory" in str(error).casefold():
                oom += 1
            errors.append(
                {
                    "record_id": record_id,
                    "code": getattr(error, "code", "generation_error"),
                    "message": f"{type(error).__name__}: {error}",
                }
            )
            selected = {key: [] for key in pools}
            rankings[record_id] = {key: [] for key in pools}
        finally:
            if has_work:
                _sync_cuda(device)
                latencies.append((time.perf_counter() - started) * 1000.0)
        linked = []
        for entity in base_entities_by_id[record_id]:
            updated = dict(entity)
            key = _entity_key(entity)
            if key in pools:
                updated["candidates"] = list(selected.get(key, ()))
            linked.append(updated)
        validate_file_payload(linked, raw_text=text)
        predictions[record_id] = linked
    runtime = _runtime_summary(latencies, entity_count, device)
    runtime["oom_occurrences"] = oom
    status = reranker.status_report()
    runtime["peak_vram_bytes"] = max(
        int(runtime["peak_vram_bytes"]),
        int(status["runtime"]["peak_vram_bytes"]),
    )
    return predictions, rankings, errors, runtime


def _preload_cross(reranker: CrossEncoderReranker) -> Mapping[str, Any] | None:
    scorer = reranker.scorer
    preflight = getattr(scorer, "preflight_availability", None)
    if callable(preflight):
        preflight()
    metadata = getattr(scorer, "runtime_metadata", None)
    return metadata() if callable(metadata) else None


def _preload_llm(reranker: LLMFixedPoolReranker) -> None:
    load = getattr(reranker.generator, "load", None)
    if callable(load):
        load()


def _preload_linker(linker: CandidateSetLinker) -> None:
    encoder = getattr(linker, "embedding_encoder", None)
    metadata = getattr(encoder, "runtime_metadata", None)
    if callable(metadata):
        metadata()


def _rerank_dependency_status(
    fixed_pools: FixedPools | None,
    combined_preflight_missing: bool,
    combined_error: Exception | None,
) -> dict[str, Any] | None:
    if fixed_pools is not None:
        return None
    if combined_preflight_missing:
        return _skipped_arm(
            "blocked_by_combined_pool",
            "strict combined embedding pool is unavailable",
        )
    return _failed_arm(
        "combined_pool_failed",
        combined_error or StrictArmError("fixed combined pool unavailable"),
    )


def _assert_linker_strict(
    linker: CandidateSetLinker,
    expected_method: str,
    *,
    require_exercised: bool,
) -> None:
    method = getattr(linker, "method", None)
    if method != expected_method:
        raise StrictArmError(
            f"linker method mismatch: {method!r} != {expected_method!r}"
        )
    reasons = getattr(linker, "fallback_reasons", {})
    if reasons:
        raise StrictArmError(f"implicit alias fallback detected: {reasons}")
    if require_exercised and expected_method != ALIAS_METHOD:
        effective = getattr(linker, "effective_method", None)
        if effective != expected_method:
            raise StrictArmError(
                f"requested {expected_method} but exercised {effective}"
            )


def _validate_pool(
    pool: Sequence[CandidateScore],
    terminology: str,
    index: TerminologyIndex,
) -> None:
    seen: set[str] = set()
    for candidate in pool:
        if not isinstance(candidate, CandidateScore):
            raise StrictArmError("fixed pool must contain CandidateScore objects")
        if candidate.terminology != terminology:
            raise StrictArmError(
                f"candidate {candidate.code!r} crosses terminology boundary"
            )
        if candidate.code in seen:
            raise StrictArmError(f"duplicate candidate code: {candidate.code}")
        if candidate.code not in index.terms_by_code:
            raise StrictArmError(
                f"candidate code absent from {terminology}: {candidate.code}"
            )
        if not math.isfinite(candidate.score):
            raise StrictArmError(f"non-finite score for candidate {candidate.code}")
        seen.add(candidate.code)


def _unique_linkable_entities(
    entities: Sequence[Mapping[str, Any]],
    record_id: str,
    source: str,
) -> dict[EntityKey, Mapping[str, Any]]:
    by_key: dict[EntityKey, Mapping[str, Any]] = {}
    for entity in entities:
        if entity.get("type") not in TYPE_TO_TERMINOLOGY:
            continue
        key = _entity_key(entity)
        if key in by_key:
            raise StressCandidateInputError(
                f"duplicate {source} entity key for {record_id}: {key}"
            )
        by_key[key] = entity
    return by_key


def _entity_key(entity: Mapping[str, Any]) -> EntityKey:
    start, end = entity["position"]
    return int(start), int(end), str(entity["type"])


def _fixed_pool_codes(
    fixed_pools: FixedPools,
) -> dict[str, dict[EntityKey, list[str]]]:
    return {
        record_id: {
            key: [candidate.code for candidate in pool]
            for key, pool in pools.items()
        }
        for record_id, pools in fixed_pools.items()
    }


def _stress_records_fingerprint(records: Sequence[Mapping[str, Any]]) -> str:
    rows = [
        {
            "id": str(record["id"]),
            "text": str(record["text"]),
            "entities": [
                {
                    "text": entity["text"],
                    "position": entity["position"],
                    "type": entity["type"],
                    "assertions": entity["assertions"],
                    "candidates": entity["candidates"],
                }
                for entity in record["entities"]
            ],
        }
        for record in sorted(records, key=lambda row: str(row["id"]))
    ]
    encoded = json.dumps(
        rows,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _runtime_summary(
    latencies_ms: Sequence[float],
    entity_count: int,
    device: str,
) -> dict[str, float | int | str]:
    total = sum(latencies_ms)
    return {
        "scope": "document call; model preload excluded",
        "document_calls": len(latencies_ms),
        "entities": entity_count,
        "latency_p50_ms": statistics.median(latencies_ms) if latencies_ms else 0.0,
        "latency_p95_ms": _percentile(latencies_ms, 0.95),
        "latency_total_ms": total,
        "documents_per_minute": _safe_rate(len(latencies_ms) * 60000.0, total),
        "entities_per_second": _safe_rate(entity_count * 1000.0, total),
        "peak_vram_bytes": _cuda_peak(device),
        "oom_occurrences": 0,
    }


def _completed_arm(
    metrics: Mapping[str, Any],
    *,
    runtime: Mapping[str, Any],
    details: Mapping[str, Any] | None = None,
    acceptance_passed: bool = True,
) -> dict[str, Any]:
    return {
        "status": "completed",
        "reason_code": None,
        "message": None,
        "fallback_used": False,
        "substitute_used": False,
        "metrics": dict(metrics),
        "runtime": dict(runtime),
        "details": dict(details or {}),
        "acceptance": {"passed": acceptance_passed},
    }


def _skipped_arm(code: str, message: str) -> dict[str, Any]:
    return {
        "status": "skipped",
        "reason_code": code,
        "message": message,
        "fallback_used": False,
        "substitute_used": False,
        "metrics": None,
        "runtime": None,
        "details": {},
        "acceptance": {"passed": False},
    }


def _failed_arm(code: str, error: Exception) -> dict[str, Any]:
    return {
        "status": "failed",
        "reason_code": code,
        "message": f"{type(error).__name__}: {error}",
        "fallback_used": False,
        "substitute_used": False,
        "metrics": None,
        "runtime": None,
        "details": {
            "oom": "out of memory" in str(error).casefold(),
        },
        "acceptance": {"passed": False},
    }


def _missing_embedding_artifacts(model_path: Path, index_root: Path) -> list[str]:
    missing = []
    if not model_path.is_dir():
        missing.append(str(model_path))
    for filename in EMBEDDING_INDEX_FILENAMES.values():
        path = index_root / filename
        if not path.is_file():
            missing.append(str(path))
    return sorted(missing)


def _validated_methods(methods: Sequence[str]) -> set[str]:
    requested = set(map(str, methods))
    unknown = sorted(requested - set(STRESS_ARMS))
    if unknown:
        raise StressCandidateInputError(f"unknown stress arm(s): {unknown}")
    if not requested:
        raise StressCandidateInputError("at least one stress arm is required")
    return requested


def _sync_cuda(device: str) -> None:
    if not device.startswith("cuda"):
        return
    import torch  # noqa: PLC0415

    torch.cuda.synchronize(device)


def _reset_cuda_peak(device: str) -> None:
    if not device.startswith("cuda"):
        return
    import torch  # noqa: PLC0415

    torch.cuda.reset_peak_memory_stats(device)


def _cuda_peak(device: str) -> int:
    if not device.startswith("cuda"):
        return 0
    import torch  # noqa: PLC0415

    return int(torch.cuda.max_memory_allocated(device))


def _percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _safe_rate(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


__all__ = [
    "ALIAS_ARM",
    "COMBINED_ARM",
    "CROSS_ENCODER_ARM",
    "EMBEDDING_ARM",
    "EntityKey",
    "FixedPools",
    "LLM_ARM",
    "STRESS_ARMS",
    "StressCandidateEvaluationError",
    "StressCandidateInputError",
    "StrictArmError",
    "candidate_arm_metrics",
    "evaluate_candidate_stress",
    "fixed_pool_fingerprint",
    "materialize_fixed_combined_pools",
    "validate_candidate_stress_inputs",
]
