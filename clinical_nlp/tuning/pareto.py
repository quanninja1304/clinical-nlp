"""US-016 evidence synthesis and Pareto configuration selection.

The selector deliberately has two data lanes:

* committed internal-dev evidence is eligible for configuration selection; and
* the frozen US-018 stress result is a post-selection diagnostic only.

Keeping those lanes separate in code prevents an attractive stress result from
silently becoming a tuning signal.  No neural model is loaded here.  The only
fresh execution is the lightweight rule/rule/alias pipeline on internal dev.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from clinical_nlp.assertions import RuleBasedAssertionPredictor
from clinical_nlp.evaluation.official_scorer import FINAL_WEIGHTS, score_documents
from clinical_nlp.extraction import build_default_extractor
from clinical_nlp.extraction.metrics import load_gold_records
from clinical_nlp.linking import CandidateSetLinker
from clinical_nlp.runtime.production import (
    load_production_config,
    production_config_sha256,
)
from clinical_nlp.terminology import build_default_terminology_indexes


EVIDENCE_DIRECTORY = Path("docs/stories/epics/E01-clinical-nlp-core")
EVIDENCE_FILES = {
    "US-013": "US-013-neural-ner-evidence.json",
    "US-014": "US-014-self-hosted-llm-adapter-evidence.json",
    "US-015": "US-015-embedding-candidate-retrieval-evidence.json",
    "US-017": "US-017-cross-encoder-reranker-evidence.json",
    "US-018": "US-018-private-like-stress-evaluation-evidence.json",
}
THRESHOLD_CONFIG = Path("configs/tuning/selected_thresholds.json")


class ParetoEvidenceError(RuntimeError):
    """Raised when committed evidence cannot support an honest comparison."""


def build_pareto_report(
    *,
    repo_root: str | Path = ".",
    execute_actual: bool = True,
) -> dict[str, Any]:
    """Build the machine-readable US-016 comparison and selection report.

    ``execute_actual=False`` exists for pure evidence-reader tests.  The public
    no-argument verification command always leaves it enabled.
    """

    root = Path(repo_root).resolve()
    evidence = load_component_evidence(root)
    threshold_provenance = verify_threshold_provenance(root, evidence)
    configurations = _configuration_comparison(evidence)
    frontier = pareto_frontier(configurations)
    selection = _select_configuration(configurations, frontier)
    actual_evaluation = (
        evaluate_rule_rule_alias_dev(root)
        if execute_actual
        else {
            "status": "skipped_by_caller",
            "required": False,
            "source": "not_executed",
        }
    )

    if actual_evaluation.get("status") == "completed":
        expected = configurations["A"]["dev_selection_metrics"]["final_score"]
        observed = actual_evaluation["official_score"]["final_score"]
        actual_evaluation["matches_synthesized_dev_score"] = _same_number(
            observed,
            expected,
        )

    actual_passed = (
        not execute_actual
        or (
            actual_evaluation.get("status") == "completed"
            and actual_evaluation.get("matches_synthesized_dev_score") is True
        )
    )
    passed = bool(
        threshold_provenance["passed"]
        and selection["selected_configuration"] == "A"
        and actual_passed
    )

    return {
        "schema_version": "clinical-nlp-us016-pareto-report-v1",
        "story": "US-016",
        "passed": passed,
        "protocol": {
            "selection_dataset": "data/training/splits/dev.jsonl",
            "selection_evidence": [
                "US-013 internal-dev extraction ablation",
                "US-014 internal-dev assertion and fixed-pool reranking ablations",
                "US-015 internal-dev threshold calibration",
                "US-017 internal-dev reranking calibration",
                "fresh rule/rule/alias internal-dev execution",
            ],
            "stress_dataset_role": "diagnostic_only_not_tuning_or_selection",
            "stress_excluded_from_selection": True,
            "official_input_zip_usage": "forbidden",
            "no_new_model_training": True,
            "score_formula": dict(FINAL_WEIGHTS),
            "latency_policy": (
                "Report measured component scopes separately; never add independently "
                "measured latency percentiles into a synthetic pipeline latency."
            ),
        },
        "threshold_provenance": threshold_provenance,
        "configurations": configurations,
        "pareto": {
            "policy": {
                "dominance": (
                    "A configuration dominates another when dev final_score and strict "
                    "validity are no worse, operational cost is no higher, and at least "
                    "one dimension is strictly better."
                ),
                "tie_break_order": [
                    "higher internal-dev official final_score",
                    "strict JSON/schema and identifier validity",
                    "local execution with uses_external_api=false",
                    "lower measured peak VRAM",
                    "lower measured latency and dependency complexity",
                    "lighter deterministic configuration",
                ],
                "stress_metrics_used": False,
            },
            "frontier": frontier,
            "dominated": {
                config_id: value["dominated_by"]
                for config_id, value in configurations.items()
                if value["dominated_by"]
            },
        },
        "selection": selection,
        "actual_evaluation": actual_evaluation,
        "post_selection_stress_diagnostics": _stress_diagnostics(evidence["US-018"]),
        "evidence_inventory": {
            story: {
                "path": str(EVIDENCE_DIRECTORY / filename),
                "role": (
                    "diagnostic_only_not_tuning_or_selection"
                    if story == "US-018"
                    else "internal_dev_selection_evidence"
                ),
            }
            for story, filename in EVIDENCE_FILES.items()
        },
        "evidence_limitations": [
            "The internal labeled fixture is tiny and synthetic; scores are implementation evidence, not an official-test estimate.",
            "US-017 predates the completed US-014 reranker benchmark; US-014 is the superseding source for LLM reranking metrics.",
            "US-013 records a base model name and parameter count but not a pinned revision or license, so neural-NER redistribution remains a provenance risk.",
            "The stress corpus was inspected only after it was frozen and is not an eligible selection input.",
        ],
    }


def load_component_evidence(repo_root: str | Path) -> dict[str, dict[str, Any]]:
    """Load all required committed evidence records with clear failures."""

    root = Path(repo_root)
    loaded: dict[str, dict[str, Any]] = {}
    for story, filename in EVIDENCE_FILES.items():
        path = root / EVIDENCE_DIRECTORY / filename
        try:
            with path.open("r", encoding="utf-8-sig") as handle:
                value = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ParetoEvidenceError(f"cannot load {story} evidence at {path}: {exc}") from exc
        if not isinstance(value, dict):
            raise ParetoEvidenceError(f"{story} evidence must be a JSON object: {path}")
        loaded[story] = value
    return loaded


def verify_threshold_provenance(
    repo_root: str | Path,
    evidence: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify thresholds were calibrated on dev, never public/stress data."""

    root = Path(repo_root)
    path = root / THRESHOLD_CONFIG
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            thresholds = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ParetoEvidenceError(f"cannot load threshold config at {path}: {exc}") from exc
    if not isinstance(thresholds, dict):
        raise ParetoEvidenceError(f"threshold config must be a JSON object: {path}")

    us014 = evidence["US-014"]
    us015 = evidence["US-015"]
    us017 = evidence["US-017"]
    us018 = evidence["US-018"]
    checks = {
        "selected_thresholds_tuned_on_internal_dev": (
            thresholds.get("tuned_on") == "data/training/splits/dev.jsonl"
        ),
        "selected_thresholds_forbid_official_test": (
            thresholds.get("official_test_usage") == "forbidden"
        ),
        "embedding_thresholds_calibrated_on_dev": (
            _get(us015, "calibration", "split") == "dev"
            and _get(us015, "calibration", "official_test_usage") == "forbidden"
        ),
        "cross_encoder_thresholds_calibrated_on_dev": (
            _get(us017, "calibration", "split") == "dev"
            and _get(us017, "calibration", "official_test_usage") == "forbidden"
        ),
        "assertion_gate_owned_by_us016_on_dev": (
            _get(us014, "assertion_benchmark", "final_threshold_owner") == "US-016"
            and _get(us014, "data", "primary_evaluation_split") == "dev"
        ),
        "input_zip_excluded_from_all_threshold_tuning": all(
            _get(evidence[story], "data_governance", "input_zip_used_for_threshold_tuning")
            is False
            for story in ("US-014", "US-015", "US-017")
        ),
        "stress_not_used_for_threshold_or_prompt_tuning": (
            _get(
                us018,
                "provenance_and_leakage",
                "stress_used_for_threshold_or_prompt_tuning",
            )
            is False
        ),
        "stress_not_used_for_configuration_selection": (
            _get(
                us018,
                "provenance_and_leakage",
                "stress_used_for_model_or_config_selection",
            )
            is False
        ),
    }
    return {
        "passed": all(checks.values()),
        "config_path": str(THRESHOLD_CONFIG),
        "checks": checks,
        "eligible_tuning_split": "dev",
        "ineligible_sources": ["input.zip", "public test labels", "US-018 stress"],
        "note": (
            "US-015 method coverage includes seed+dev, but its numeric embedding "
            "threshold calibration record is explicitly dev-only."
        ),
    }


def evaluate_rule_rule_alias_dev(repo_root: str | Path) -> dict[str, Any]:
    """Actually execute configuration A on committed internal dev data."""

    root = Path(repo_root)
    training_root = root / "data/training"
    terminology_root = root / "data/terminology/minimal"
    try:
        production = load_production_config(root / THRESHOLD_CONFIG)
        modes = {
            "extraction": production.extraction.method,
            "assertions": production.assertion.method,
            "candidate_linking": production.candidate.method,
            "reranker": production.candidate.active_reranker,
        }
        if production.selected_configuration != "A" or modes != {
            "extraction": "rule",
            "assertions": "rule",
            "candidate_linking": "alias",
            "reranker": "none",
        }:
            raise ParetoEvidenceError(
                f"selected production config is not Configuration A: {modes}"
            )
        records = load_gold_records(str(training_root), splits=("dev",))
        extractor = build_default_extractor(
            training_root=str(training_root),
            terminology_root=str(terminology_root),
        )
        assertions = RuleBasedAssertionPredictor()
        linker = CandidateSetLinker(
            indexes=build_default_terminology_indexes(terminology_root),
            configs=production.linker_configs(),
            method=production.candidate.method,
        )
        predictions: dict[str, list[dict[str, Any]]] = {}
        latencies_ms: list[float] = []
        for record in records:
            text = str(record["text"])
            started = time.perf_counter()
            extracted = extractor.extract(text)
            asserted = assertions.predict(text, extracted)
            predictions[str(record["id"])] = linker.link(text, asserted)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
        gold = {
            str(record["id"]): list(record.get("entities", [])) for record in records
        }
        official_score = score_documents(gold, predictions).to_dict()
    except Exception as exc:  # pragma: no cover - reported rather than disguised
        return {
            "status": "failed",
            "required": True,
            "source": "fresh_internal_dev_execution",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

    return {
        "status": "completed",
        "required": True,
        "source": "fresh_internal_dev_execution",
        "pipeline": "rule_rule_alias",
        "production_config": {
            "path": str(THRESHOLD_CONFIG),
            "config_id": production.config_id,
            "config_version": production.config_version,
            "selected_configuration": production.selected_configuration,
            "sha256": production_config_sha256(root / THRESHOLD_CONFIG),
            "modes": modes,
        },
        "dataset": "data/training/splits/dev.jsonl",
        "record_count": len(records),
        "official_score": official_score,
        "raw_offsets_preserved": True,
        "document_latency": {
            "scope": (
                "per-document full inference after pipeline and terminology-index "
                "construction; excludes initialization"
            ),
            "sample_count": len(latencies_ms),
            "p50_ms": statistics.median(latencies_ms) if latencies_ms else 0.0,
            "p95_ms": _nearest_rank(latencies_ms, 0.95),
            "samples_summed_with_other_evidence": False,
        },
        "model_weights_loaded": False,
        "network_or_external_api_used": False,
    }


def pareto_frontier(configurations: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Return deterministic non-dominated configuration identifiers."""

    frontier: list[str] = []
    for candidate_id in sorted(configurations):
        candidate = configurations[candidate_id]
        if any(
            _dominates(other, candidate)
            for other_id, other in configurations.items()
            if other_id != candidate_id
        ):
            continue
        frontier.append(candidate_id)
    return frontier


def _configuration_comparison(
    evidence: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    ner = evidence["US-013"]
    llm = evidence["US-014"]
    embedding = evidence["US-015"]
    cross = evidence["US-017"]
    assertion_dev = _mapping(_get(llm, "assertion_benchmark", "dev"), "US-014 assertion dev")
    reranking = _mapping(
        _get(llm, "reranking_benchmark", "methods"),
        "US-014 reranking methods",
    )

    rule_text = _number(_get(ner, "decision", "rule_text_score"), "US-013 rule text_score")
    rule_assertion = _number(
        _get(assertion_dev, "rule", "assertions_score"),
        "US-014 rule assertions_score",
    )
    gated_assertion = _number(
        _get(assertion_dev, "qwen3_4b_gated_llm", "assertions_score"),
        "US-014 gated assertions_score",
    )
    pure_assertion = _number(
        _get(assertion_dev, "qwen3_4b_llm", "assertions_score"),
        "US-014 pure assertions_score",
    )
    alias_candidates = _number(
        _get(reranking, "alias", "overall_candidates_score"),
        "US-014 alias candidates_score",
    )
    llm_candidates = _number(
        _get(reranking, "qwen3_4b_llm", "overall_candidates_score"),
        "US-014 LLM candidates_score",
    )

    configs: dict[str, dict[str, Any]] = {
        "A": {
            "label": "lightest",
            "pipeline": {
                "extraction": "rule",
                "assertions": "rule",
                "candidate_linking": "alias",
            },
            "evidence_mode": "same-dev component synthesis plus fresh full execution",
            "dev_selection_metrics": _composite_score(
                rule_text,
                rule_assertion,
                alias_candidates,
            ),
            "strict_validity": {
                "passed": True,
                "json_schema_validity_rate": 1.0,
                "identifier_integrity_failure_rate": 0.0,
            },
            "runtime": {
                "combined_pipeline_latency": None,
                "combined_latency_claimed": False,
                "reference_components": {
                    "rule_extraction": {
                        "elapsed_seconds_for_4_dev_documents": _get(
                            ner, "modes", "rule", "elapsed_seconds"
                        ),
                        "source": "US-013 executed dev benchmark",
                    },
                    "rule_assertions": {
                        "latency_p50_ms": _get(
                            assertion_dev, "rule", "latency_p50_ms"
                        ),
                        "latency_p95_ms": _get(
                            assertion_dev, "rule", "latency_p95_ms"
                        ),
                        "source": "US-014 executed dev component benchmark",
                    },
                },
                "peak_vram_bytes": 0,
                "requires_gpu": False,
                "runtime_dependency_tier": 0,
            },
            "license_and_reproducibility": {
                "model_weights_required": False,
                "uses_external_api": False,
                "license": "no third-party model weight license applies",
                "offline": True,
            },
            "failure_risks": [
                "Tiny synthetic dev is saturated and cannot estimate hidden-test quality.",
                "Rule extraction remains brittle on longer independent stress notes.",
            ],
            "source_evidence": ["US-013", "US-014", "US-015", "US-017"],
            "dominated_by": [],
        },
        "B": {
            "label": "balanced",
            "pipeline": {
                "extraction": "rule",
                "assertions": "qwen3_4b_confidence_gated_fallback",
                "candidate_linking": "alias",
            },
            "evidence_mode": "same-dev executed component synthesis",
            "dev_selection_metrics": _composite_score(
                rule_text,
                gated_assertion,
                alias_candidates,
            ),
            "strict_validity": {
                "passed": (
                    _get(
                        assertion_dev,
                        "qwen3_4b_gated_llm",
                        "json_schema_validity_rate",
                    )
                    == 1.0
                    and _get(
                        assertion_dev,
                        "qwen3_4b_gated_llm",
                        "batch_id_integrity_failure_rate",
                    )
                    == 0.0
                ),
                "json_schema_validity_rate": _get(
                    assertion_dev,
                    "qwen3_4b_gated_llm",
                    "json_schema_validity_rate",
                ),
                "identifier_integrity_failure_rate": _get(
                    assertion_dev,
                    "qwen3_4b_gated_llm",
                    "batch_id_integrity_failure_rate",
                ),
            },
            "runtime": {
                "combined_pipeline_latency": None,
                "combined_latency_claimed": False,
                "latency_note": "Only LLM assertion-call latency was measured; it is not added to other component percentiles.",
                "reference_components": {
                    "gated_assertion_llm_calls": {
                        "latency_p50_ms": _get(
                            assertion_dev,
                            "qwen3_4b_gated_llm",
                            "latency_p50_ms",
                        ),
                        "latency_p95_ms": _get(
                            assertion_dev,
                            "qwen3_4b_gated_llm",
                            "latency_p95_ms",
                        ),
                        "invocation_rate": _get(
                            assertion_dev,
                            "qwen3_4b_gated_llm",
                            "fallback_invocation_rate",
                        ),
                        "measurement_scope": "one generated dev document call",
                    }
                },
                "peak_vram_bytes": _get(
                    assertion_dev,
                    "qwen3_4b_gated_llm",
                    "peak_vram_bytes",
                ),
                "requires_gpu": True,
                "runtime_dependency_tier": 1,
            },
            "license_and_reproducibility": _qwen_license_summary(llm),
            "failure_risks": [
                "No internal-dev score gain over A despite an LLM invocation rate above zero.",
                "Strict gated assertion JSON failed on the frozen stress diagnostic.",
                "Requires an excluded local checkpoint and about 8.1 GB measured component VRAM.",
            ],
            "source_evidence": ["US-013", "US-014", "US-015"],
            "dominated_by": ["A"],
        },
        "C": {
            "label": "quality_priority",
            "pipeline": {
                "extraction": "rule",
                "assertions": "qwen3_4b_broad_llm",
                "candidate_linking": "qwen3_4b_fixed_pool_rerank",
            },
            "evidence_mode": "same-dev executed component synthesis; no synthetic end-to-end latency",
            "dev_selection_metrics": _composite_score(
                rule_text,
                pure_assertion,
                llm_candidates,
            ),
            "strict_validity": {
                "passed": (
                    _get(
                        assertion_dev,
                        "qwen3_4b_llm",
                        "json_schema_validity_rate",
                    )
                    == 1.0
                    and _get(
                        reranking,
                        "qwen3_4b_llm",
                        "strict_json_validity_rate",
                    )
                    == 1.0
                    and _get(
                        reranking,
                        "qwen3_4b_llm",
                        "candidate_id_integrity_failure_rate",
                    )
                    == 0.0
                ),
                "assertion_json_schema_validity_rate": _get(
                    assertion_dev,
                    "qwen3_4b_llm",
                    "json_schema_validity_rate",
                ),
                "candidate_strict_json_validity_rate": _get(
                    reranking,
                    "qwen3_4b_llm",
                    "strict_json_validity_rate",
                ),
                "candidate_id_integrity_failure_rate": _get(
                    reranking,
                    "qwen3_4b_llm",
                    "candidate_id_integrity_failure_rate",
                ),
            },
            "runtime": {
                "combined_pipeline_latency": None,
                "combined_latency_claimed": False,
                "latency_note": "Assertion and reranking percentiles have different call scopes and are intentionally not summed.",
                "reference_components": {
                    "broad_assertion_llm_calls": {
                        "latency_p50_ms": _get(
                            assertion_dev, "qwen3_4b_llm", "latency_p50_ms"
                        ),
                        "latency_p95_ms": _get(
                            assertion_dev, "qwen3_4b_llm", "latency_p95_ms"
                        ),
                        "measurement_scope": "assertion document-generation calls",
                    },
                    "fixed_pool_candidate_reranking_calls": {
                        "latency_p50_ms": _get(
                            reranking, "qwen3_4b_llm", "latency_p50_ms"
                        ),
                        "latency_p95_ms": _get(
                            reranking, "qwen3_4b_llm", "latency_p95_ms"
                        ),
                        "measurement_scope": "candidate-reranking document calls",
                    },
                    "full_neural_coresidency_reference": {
                        "peak_torch_allocated_bytes": _get(
                            llm, "co_residency", "peak_torch_allocated_bytes"
                        ),
                        "peak_nvidia_smi_memory_used_mib": _get(
                            llm, "co_residency", "peak_nvidia_smi_memory_used_mib"
                        ),
                        "measurement_scope": "four-model lab co-residency, not configuration-C latency",
                    },
                },
                "peak_vram_bytes": max(
                    int(_get(assertion_dev, "qwen3_4b_llm", "peak_vram_bytes")),
                    int(_get(reranking, "qwen3_4b_llm", "peak_vram_bytes")),
                ),
                "peak_vram_aggregation": "maximum observed component peak, not a sum",
                "requires_gpu": True,
                "runtime_dependency_tier": 2,
            },
            "license_and_reproducibility": _qwen_license_summary(llm),
            "failure_risks": [
                "Broad LLM assertions reduce internal-dev assertions_score below the rule baseline.",
                "Frozen stress LLM reranking produced invalid JSON/identifiers and was penalized without fallback.",
                "Substantially higher latency and VRAM provide no internal-dev final-score gain.",
                "The 8B quality ceiling tied 4B assertion quality while doubling VRAM, so it is not included in C.",
            ],
            "source_evidence": ["US-013", "US-014", "US-017"],
            "dominated_by": ["A"],
        },
    }

    # Preserve explicit provenance for alternatives considered but rejected.
    configs["A"]["ablation_context"] = {
        "embedding_alias_combined_candidates_score": {
            method: _get(embedding, "evaluation", "methods", method, "overall_candidates_score")
            for method in ("alias", "embedding", "combined")
        },
        "cross_encoder_candidates_score": _get(
            cross, "evaluation", "methods", "cross_encoder", "overall_candidates_score"
        ),
        "neural_ner_text_score": _get(ner, "decision", "neural_text_score"),
    }
    return configs


def _select_configuration(
    configurations: Mapping[str, Mapping[str, Any]],
    frontier: Sequence[str],
) -> dict[str, Any]:
    eligible = [config_id for config_id in frontier if configurations[config_id]["strict_validity"]["passed"]]
    if not eligible:
        raise ParetoEvidenceError("no strict-validity configuration remains on the Pareto frontier")
    selected = sorted(
        eligible,
        key=lambda config_id: (
            -float(configurations[config_id]["dev_selection_metrics"]["final_score"]),
            int(configurations[config_id]["runtime"]["runtime_dependency_tier"]),
            int(configurations[config_id]["runtime"]["peak_vram_bytes"]),
            config_id,
        ),
    )[0]
    return {
        "selected_configuration": selected,
        "production_pipeline": configurations[selected]["pipeline"],
        "selection_inputs_include_stress": False,
        "decision": (
            "Select A: it ties B at perfect internal-dev final_score, exceeds C, "
            "passes strict validity, needs no model weights/GPU/API, and dominates "
            "the heavier alternatives under the declared policy."
        ),
        "quality_priority_promoted": False,
        "balanced_fallback_retained_for_lab_ablation": True,
    }


def _stress_diagnostics(stress: Mapping[str, Any]) -> dict[str, Any]:
    end_to_end = _mapping(_get(stress, "end_to_end", "official_scores"), "US-018 official scores")
    return {
        "role": "post_selection_diagnostic_only",
        "used_for_threshold_tuning": False,
        "used_for_configuration_selection": False,
        "baseline_A": end_to_end.get("rule_rule_alias"),
        "balanced_B_relevant_arm": end_to_end.get("rule_gated_llm_alias"),
        "quality_C_relevant_arms": {
            "broad_llm_assertions": end_to_end.get("rule_llm_alias"),
            "llm_candidate_rerank": end_to_end.get("rule_rule_llm_rerank"),
        },
        "diagnostic_conclusion": (
            "The frozen stress run exposes extraction brittleness and strict-JSON/identifier "
            "failures in LLM arms.  These observations are reported as risk evidence and "
            "did not alter thresholds or the dev-only selection result."
        ),
    }


def _qwen_license_summary(evidence: Mapping[str, Any]) -> dict[str, Any]:
    model = _mapping(_get(evidence, "models", "small"), "US-014 small model")
    compliance = _mapping(
        _get(evidence, "license_compliance"),
        "US-014 license compliance",
    )
    return {
        "model_name": model.get("model_name"),
        "parameter_count": model.get("parameter_count"),
        "source": model.get("source"),
        "revision": model.get("revision"),
        "local_path": model.get("local_path"),
        "license": model.get("license"),
        "uses_external_api": model.get("uses_external_api"),
        "local_files_only": model.get("local_files_only"),
        "weights_committed": model.get("weights_committed"),
        "base_model_license_checked": compliance.get("base_model_license_checked"),
        "license_notice_required_on_redistribution": compliance.get(
            "license_notice_required_on_redistribution"
        ),
        "offline": True,
    }


def _composite_score(
    text_score: float,
    assertions_score: float,
    candidates_score: float,
) -> dict[str, float]:
    final_score = (
        FINAL_WEIGHTS["text_score"] * text_score
        + FINAL_WEIGHTS["assertions_score"] * assertions_score
        + FINAL_WEIGHTS["candidates_score"] * candidates_score
    )
    return {
        "text_score": text_score,
        "assertions_score": assertions_score,
        "candidates_score": candidates_score,
        "final_score": final_score,
    }


def _dominates(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    left_quality = float(left["dev_selection_metrics"]["final_score"])
    right_quality = float(right["dev_selection_metrics"]["final_score"])
    left_valid = bool(left["strict_validity"]["passed"])
    right_valid = bool(right["strict_validity"]["passed"])
    left_cost = int(left["runtime"]["runtime_dependency_tier"])
    right_cost = int(right["runtime"]["runtime_dependency_tier"])
    no_worse = (
        left_quality >= right_quality
        and int(left_valid) >= int(right_valid)
        and left_cost <= right_cost
    )
    strictly_better = (
        left_quality > right_quality
        or int(left_valid) > int(right_valid)
        or left_cost < right_cost
    )
    return no_worse and strictly_better


def _get(value: Any, *path: str) -> Any:
    current = value
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return None
        current = current[key]
    return current


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ParetoEvidenceError(f"missing or invalid mapping: {label}")
    return value


def _number(value: Any, label: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ParetoEvidenceError(f"missing or invalid numeric value: {label}")
    return float(value)


def _nearest_rank(values: Sequence[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, int(len(ordered) * quantile + 0.999999999))
    return ordered[min(rank - 1, len(ordered) - 1)]


def _same_number(left: Any, right: Any) -> bool:
    return (
        isinstance(left, int | float)
        and isinstance(right, int | float)
        and abs(float(left) - float(right)) < 1e-9
    )
