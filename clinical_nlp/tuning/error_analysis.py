"""Dev-set error analysis and threshold sweep reporting."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from clinical_nlp.assertions import RuleBasedAssertionPredictor, evaluate_assertions
from clinical_nlp.data import check_test_set_leakage
from clinical_nlp.evaluation.official_scorer import score_documents
from clinical_nlp.extraction import build_default_extractor, evaluate_extraction
from clinical_nlp.extraction.metrics import load_gold_records
from clinical_nlp.linking import CandidateSetLinker, evaluate_candidate_linking
from clinical_nlp.linking.candidate_set import (
    DEFAULT_TYPE_CONFIGS,
    DIAGNOSIS,
    MEDICATION,
    LinkerConfig,
)
from clinical_nlp.runtime.production import (
    load_production_config,
    production_config_sha256,
)
from clinical_nlp.terminology import ICD10, RXNORM


DEFAULT_ICD_THRESHOLDS = (0.25, 0.5, 0.75, 1.0)
DEFAULT_RXNORM_THRESHOLDS = (0.25, 0.5, 0.75, 0.8, 1.0)

EntityKey = tuple[int, int, str]


def build_error_analysis_report(
    *,
    root: str = "data/training",
    terminology_root: str = "data/terminology/minimal",
    split: str = "dev",
    selected_threshold_config: str | Path = "configs/tuning/selected_thresholds.json",
    icd_thresholds: Sequence[float] = DEFAULT_ICD_THRESHOLDS,
    rxnorm_thresholds: Sequence[float] = DEFAULT_RXNORM_THRESHOLDS,
    pipeline: str = "baseline",
) -> dict[str, Any]:
    """Build the dev-only tuning report and optionally execute the US-016 config."""

    if pipeline not in {"baseline", "final"}:
        raise ValueError("pipeline must be baseline or final")

    leakage_report = check_test_set_leakage(root, scope="tuning")
    if not leakage_report.passed:
        return {
            "passed": False,
            "blocked_by": "test_set_leakage",
            "leakage_guard": leakage_report.to_dict(),
        }

    records = load_gold_records(root, splits=(split,))
    base_entities_by_id = _base_entities_by_id(
        records,
        training_root=root,
        terminology_root=terminology_root,
    )

    baseline_result = _run_experiment(records, base_entities_by_id, DEFAULT_TYPE_CONFIGS)
    experiments = _threshold_sweep(
        records,
        base_entities_by_id,
        icd_thresholds=icd_thresholds,
        rxnorm_thresholds=rxnorm_thresholds,
    )
    selected = _select_experiment(experiments, baseline_result)
    selected_configs = _configs_from_thresholds(
        icd_threshold=float(selected["thresholds"][ICD10]),
        rxnorm_threshold=float(selected["thresholds"][RXNORM]),
    )
    production_config = None
    effective_configs = selected_configs
    if pipeline == "final":
        production_config = load_production_config(selected_threshold_config)
        effective_modes = {
            "extraction": production_config.extraction.method,
            "assertion": production_config.assertion.method,
            "candidate_linking": production_config.candidate.method,
            "reranker": production_config.candidate.active_reranker,
        }
        expected_modes = {
            "extraction": "rule",
            "assertion": "rule",
            "candidate_linking": "alias",
            "reranker": "none",
        }
        if effective_modes != expected_modes:
            raise ValueError(
                "final error analysis currently requires selected rule/rule/alias "
                f"without a reranker, observed {effective_modes}"
            )
        effective_configs = production_config.linker_configs()

    tuned_result = _run_experiment(records, base_entities_by_id, effective_configs)
    persisted_config = _read_threshold_config(selected_threshold_config)
    config_alignment = _threshold_config_alignment(
        selected_configs,
        persisted_config,
        config_path=selected_threshold_config,
    )

    return {
        "passed": config_alignment["passed"],
        "pipeline": pipeline,
        "tuning_data": {
            "root": root,
            "split": split,
            "record_count": len(records),
            "official_test_usage": "forbidden",
        },
        "leakage_guard": leakage_report.to_dict(),
        "score_before": baseline_result["official_score"],
        "score_after": tuned_result["official_score"],
        "selected_final_configuration": _configuration_summary(selected_configs),
        "executed_final_configuration": (
            {
                "config_id": production_config.config_id,
                "config_version": production_config.config_version,
                "selected_configuration": production_config.selected_configuration,
                "source_path": str(production_config.source_path),
                "sha256": production_config_sha256(selected_threshold_config),
                "modes": {
                    "extraction": production_config.extraction.method,
                    "assertion": production_config.assertion.method,
                    "candidate_linking": production_config.candidate.method,
                    "reranker": production_config.candidate.active_reranker,
                },
                "execution_status": "completed",
            }
            if production_config is not None
            else None
        ),
        "persisted_threshold_config": persisted_config,
        "threshold_config_alignment": config_alignment,
        "type_thresholds": {
            "strategy": "deterministic_rule_based",
            "learned_thresholds": "not_applicable",
            "macro_f1_safety_floor": 0.4,
        },
        "threshold_sweep": experiments,
        "change_log": _change_log(experiments, selected),
        "error_buckets": {
            "extraction_type": tuned_result["diagnostics"]["extraction"],
            "assertions": tuned_result["diagnostics"]["assertions"],
            "candidate_linking": tuned_result["diagnostics"]["candidate_linking"],
        },
        "reviewed_examples": _reviewed_examples(tuned_result["diagnostics"]),
    }


def _base_entities_by_id(
    records: Sequence[Mapping[str, Any]],
    *,
    training_root: str,
    terminology_root: str,
) -> dict[str, list[dict[str, Any]]]:
    extractor = build_default_extractor(
        training_root=training_root,
        terminology_root=terminology_root,
    )
    assertion_predictor = RuleBasedAssertionPredictor()
    entities_by_id: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        text = str(record["text"])
        extracted = extractor.extract(text)
        entities_by_id[str(record["id"])] = assertion_predictor.predict(text, extracted)
    return entities_by_id


def _run_experiment(
    records: Sequence[Mapping[str, Any]],
    base_entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    configs: Mapping[str, LinkerConfig],
) -> dict[str, Any]:
    linker = CandidateSetLinker(configs=configs)
    predictions, retrieval_pools = _link_records(records, base_entities_by_id, linker)
    gold_documents = {
        str(record["id"]): list(record.get("entities", [])) for record in records
    }
    official_score = score_documents(gold_documents, predictions).to_dict()
    extraction_report = evaluate_extraction(records, base_entities_by_id)
    assertion_report = evaluate_assertions(records, predictions)
    candidate_report = evaluate_candidate_linking(records, predictions, retrieval_pools)

    return {
        "official_score": official_score,
        "diagnostics": {
            "extraction": _extraction_bucket(extraction_report),
            "assertions": _assertion_bucket(assertion_report),
            "candidate_linking": _candidate_bucket(candidate_report),
        },
    }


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
    base_entities_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    icd_thresholds: Sequence[float],
    rxnorm_thresholds: Sequence[float],
) -> list[dict[str, Any]]:
    experiments: list[dict[str, Any]] = []
    for icd_threshold in icd_thresholds:
        for rxnorm_threshold in rxnorm_thresholds:
            configs = _configs_from_thresholds(
                icd_threshold=icd_threshold,
                rxnorm_threshold=rxnorm_threshold,
            )
            result = _run_experiment(records, base_entities_by_id, configs)
            score = result["official_score"]
            candidate = result["diagnostics"]["candidate_linking"]
            experiments.append(
                {
                    "thresholds": {
                        ICD10: icd_threshold,
                        RXNORM: rxnorm_threshold,
                    },
                    "max_candidates": {
                        ICD10: configs[DIAGNOSIS].max_candidates,
                        RXNORM: configs[MEDICATION].max_candidates,
                    },
                    "final_score": score["final_score"],
                    "text_score": score["text_score"],
                    "assertions_score": score["assertions_score"],
                    "candidates_score": score["candidates_score"],
                    "candidate_set_size": candidate["candidate_set_size"],
                    "candidate_set_jaccard": candidate["candidate_set_jaccard"],
                    "retrieval_pool_recall": candidate["retrieval_pool_recall"],
                }
            )
    return sorted(
        experiments,
        key=lambda item: (
            -float(item["final_score"]),
            -float(item["candidates_score"]),
            abs(float(item["thresholds"][ICD10]) - DEFAULT_TYPE_CONFIGS[DIAGNOSIS].threshold),
            abs(float(item["thresholds"][RXNORM]) - DEFAULT_TYPE_CONFIGS[MEDICATION].threshold),
            float(item["thresholds"][ICD10]),
            float(item["thresholds"][RXNORM]),
        ),
    )


def _select_experiment(
    experiments: Sequence[Mapping[str, Any]],
    baseline_result: Mapping[str, Any],
) -> Mapping[str, Any]:
    baseline_score = baseline_result["official_score"]
    for experiment in experiments:
        if (
            experiment["thresholds"][ICD10] == DEFAULT_TYPE_CONFIGS[DIAGNOSIS].threshold
            and experiment["thresholds"][RXNORM] == DEFAULT_TYPE_CONFIGS[MEDICATION].threshold
            and experiment["final_score"] == baseline_score["final_score"]
        ):
            return experiment
    return experiments[0]


def _configs_from_thresholds(
    *,
    icd_threshold: float,
    rxnorm_threshold: float,
) -> dict[str, LinkerConfig]:
    configs = dict(DEFAULT_TYPE_CONFIGS)
    configs[DIAGNOSIS] = replace(configs[DIAGNOSIS], threshold=icd_threshold)
    configs[MEDICATION] = replace(configs[MEDICATION], threshold=rxnorm_threshold)
    return configs


def _configuration_summary(configs: Mapping[str, LinkerConfig]) -> dict[str, Any]:
    return {
        "candidate_linking": {
            "diagnosis": _config_dict(configs[DIAGNOSIS]),
            "medication": _config_dict(configs[MEDICATION]),
        },
        "selection_policy": "prefer current default when tied for final_score on internal dev",
    }


def _config_dict(config: LinkerConfig) -> dict[str, Any]:
    return {
        "terminology": config.terminology,
        "threshold": config.threshold,
        "max_candidates": config.max_candidates,
        "retrieval_threshold": config.retrieval_threshold,
    }


def _read_threshold_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def _threshold_config_alignment(
    configs: Mapping[str, LinkerConfig],
    persisted_config: Mapping[str, Any],
    *,
    config_path: str | Path,
) -> dict[str, Any]:
    mismatches: list[str] = []
    candidate_config = persisted_config.get("candidate_linking", {})
    if not isinstance(candidate_config, Mapping):
        candidate_config = {}
        mismatches.append("candidate_linking is missing or not an object")

    for role, entity_type in (("diagnosis", DIAGNOSIS), ("medication", MEDICATION)):
        expected = _config_dict(configs[entity_type])
        observed = candidate_config.get(role, {})
        if not isinstance(observed, Mapping):
            mismatches.append(f"{role} config is missing or not an object")
            continue
        for field, expected_value in expected.items():
            observed_value = observed.get(field)
            if not _same_config_value(observed_value, expected_value):
                mismatches.append(
                    f"{role}.{field}: expected {expected_value!r}, observed {observed_value!r}"
                )

    if persisted_config.get("tuned_on") != "data/training/splits/dev.jsonl":
        mismatches.append("tuned_on must be data/training/splits/dev.jsonl")
    if persisted_config.get("official_test_usage") != "forbidden":
        mismatches.append("official_test_usage must be forbidden")
    if persisted_config.get("selection_policy") != "prefer current default when tied for final_score on internal dev":
        mismatches.append("selection_policy must match the dev-set final_score tie policy")

    return {
        "passed": not mismatches,
        "config_path": str(config_path).replace("\\", "/"),
        "mismatches": mismatches,
    }


def _same_config_value(observed: Any, expected: Any) -> bool:
    if isinstance(expected, float):
        return isinstance(observed, int | float) and abs(float(observed) - expected) < 1e-9
    return observed == expected


def _extraction_bucket(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "macro_f1": report["macro_f1"],
        "micro": report["micro"],
        "boundary_errors": report["boundary_errors"],
        "type_confusions": report["type_confusions"],
        "high_risk_type_confusions": report["high_risk_type_confusions"],
        "false_positive_examples": report["false_positive_examples"],
        "safety_floor": report["safety_floor"],
    }


def _assertion_bucket(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "assertions_score": report["assertions_score"],
        "per_label": report["per_label"],
        "scope_errors": report["scope_errors"],
        "missing_predictions": report["missing_predictions"],
        "extra_predictions": report["extra_predictions"],
    }


def _candidate_bucket(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "candidate_set_jaccard": report["candidate_set_jaccard"],
        "retrieval_pool_recall": report["retrieval_pool_recall"],
        "per_terminology": report["per_terminology"],
        "candidate_set_size": report["candidate_set_size"],
        "mismatches": report["mismatches"],
        "missing_predictions": report["missing_predictions"],
        "extra_predictions": report["extra_predictions"],
    }


def _change_log(
    experiments: Sequence[Mapping[str, Any]],
    selected: Mapping[str, Any],
) -> list[dict[str, Any]]:
    best = experiments[0]
    return [
        {
            "experiment": "threshold_sweep",
            "count": len(experiments),
            "best_final_score": best["final_score"],
            "selected_thresholds": selected["thresholds"],
            "decision": "kept current defaults when tied for top final_score",
        },
        {
            "experiment": "strict_icd_threshold",
            "observation": "higher ICD thresholds can drop contained multi-code diagnosis candidates",
        },
    ]


def _reviewed_examples(diagnostics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "extraction_type": diagnostics["extraction"]["boundary_errors"]["examples"],
        "assertions": diagnostics["assertions"]["scope_errors"]["examples"],
        "candidate_linking": diagnostics["candidate_linking"]["mismatches"]["examples"],
    }


def _entity_key(entity: Mapping[str, Any]) -> EntityKey:
    start, end = entity["position"]
    return int(start), int(end), str(entity["type"])
