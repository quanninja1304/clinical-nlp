from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from clinical_nlp.tuning.pareto import (
    build_pareto_report,
    evaluate_rule_rule_alias_dev,
    load_component_evidence,
    pareto_frontier,
    verify_threshold_provenance,
)


ROOT = Path(__file__).resolve().parents[1]


def test_evidence_synthesis_selects_lightest_without_stress_tuning() -> None:
    report = build_pareto_report(repo_root=ROOT, execute_actual=False)

    assert report["passed"] is True
    assert report["selection"]["selected_configuration"] == "A"
    assert report["pareto"]["frontier"] == ["A"]
    assert report["protocol"]["stress_excluded_from_selection"] is True
    assert report["selection"]["selection_inputs_include_stress"] is False
    assert (
        report["post_selection_stress_diagnostics"]["role"]
        == "post_selection_diagnostic_only"
    )

    configs = report["configurations"]
    assert configs["A"]["dev_selection_metrics"]["final_score"] == pytest.approx(1.0)
    assert configs["B"]["dev_selection_metrics"]["final_score"] == pytest.approx(1.0)
    assert configs["C"]["dev_selection_metrics"]["final_score"] == pytest.approx(
        0.9833333333333334
    )
    assert configs["B"]["dominated_by"] == ["A"]
    assert configs["C"]["dominated_by"] == ["A"]
    assert configs["C"]["runtime"]["combined_pipeline_latency"] is None
    assert configs["C"]["runtime"]["combined_latency_claimed"] is False


def test_threshold_provenance_is_dev_only_and_public_data_forbidden() -> None:
    evidence = load_component_evidence(ROOT)
    provenance = verify_threshold_provenance(ROOT, evidence)

    assert provenance["passed"] is True
    assert all(provenance["checks"].values())
    assert provenance["eligible_tuning_split"] == "dev"
    assert "US-018 stress" in provenance["ineligible_sources"]


def test_rule_rule_alias_actual_dev_execution_uses_official_scorer() -> None:
    actual = evaluate_rule_rule_alias_dev(ROOT)

    assert actual["status"] == "completed"
    assert actual["source"] == "fresh_internal_dev_execution"
    assert actual["pipeline"] == "rule_rule_alias"
    assert actual["production_config"]["selected_configuration"] == "A"
    assert actual["production_config"]["modes"] == {
        "extraction": "rule",
        "assertions": "rule",
        "candidate_linking": "alias",
        "reranker": "none",
    }
    assert len(actual["production_config"]["sha256"]) == 64
    assert actual["official_score"]["text_score"] == pytest.approx(1.0)
    assert actual["official_score"]["assertions_score"] == pytest.approx(1.0)
    assert actual["official_score"]["candidates_score"] == pytest.approx(1.0)
    assert actual["official_score"]["final_score"] == pytest.approx(1.0)
    assert actual["network_or_external_api_used"] is False
    assert actual["model_weights_loaded"] is False


def test_pareto_frontier_tie_breaks_on_runtime_cost() -> None:
    configs = {
        "light": {
            "dev_selection_metrics": {"final_score": 1.0},
            "strict_validity": {"passed": True},
            "runtime": {"runtime_dependency_tier": 0},
        },
        "heavy": {
            "dev_selection_metrics": {"final_score": 1.0},
            "strict_validity": {"passed": True},
            "runtime": {"runtime_dependency_tier": 2},
        },
    }

    assert pareto_frontier(configs) == ["light"]


def test_committed_us016_evidence_matches_the_selected_config() -> None:
    evidence = json.loads(
        (
            ROOT
            / "docs/stories/epics/E01-clinical-nlp-core/US-016-threshold-pareto-evidence.json"
        ).read_text(encoding="utf-8")
    )
    config_path = ROOT / evidence["production_config"]["path"]
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()

    assert evidence["status"] == "executed_and_selected"
    assert evidence["production_config"]["selected_configuration"] == "A"
    assert evidence["production_config"]["sha256"] == digest
    assert evidence["pareto_selection"]["frontier"] == ["A"]
    assert evidence["pareto_selection"]["selection_inputs_include_stress"] is False
    assert evidence["data_governance"]["input_zip_used_for_configuration_selection"] is False
    assert evidence["artifact_policy"]["committed"].startswith("small code")
