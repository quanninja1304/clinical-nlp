import json

from clinical_nlp.data import check_test_set_leakage
from clinical_nlp.tuning import build_error_analysis_report


def test_error_analysis_uses_internal_dev_split_only():
    report = build_error_analysis_report()

    assert report["passed"] is True
    assert report["tuning_data"]["split"] == "dev"
    assert report["tuning_data"]["record_count"] == 4
    assert report["tuning_data"]["official_test_usage"] == "forbidden"
    assert report["leakage_guard"]["passed"] is True


def test_report_includes_official_score_before_and_after_tuning():
    report = build_error_analysis_report()

    before = report["score_before"]
    after = report["score_after"]

    assert before["final_score"] == 1.0
    assert after["final_score"] == 1.0
    assert set(before["modules"]) == {"text", "assertions", "candidates"}
    assert after["final_score"] >= before["final_score"]


def test_error_buckets_are_separated_by_module():
    report = build_error_analysis_report()

    buckets = report["error_buckets"]

    assert set(buckets) == {"extraction_type", "assertions", "candidate_linking"}
    assert buckets["extraction_type"]["boundary_errors"]["count"] == 0
    assert buckets["assertions"]["scope_errors"]["count"] == 0
    assert buckets["candidate_linking"]["mismatches"]["count"] == 0


def test_threshold_sweep_documents_candidates_and_selected_config():
    report = build_error_analysis_report()

    selected = report["selected_final_configuration"]["candidate_linking"]
    sweep = report["threshold_sweep"]

    assert selected["diagnosis"]["threshold"] == 0.5
    assert selected["diagnosis"]["max_candidates"] == 5
    assert selected["medication"]["threshold"] == 0.8
    assert selected["medication"]["max_candidates"] == 3
    assert report["type_thresholds"]["strategy"] == "deterministic_rule_based"
    assert any(row["thresholds"]["icd10"] == 0.75 for row in sweep)
    assert all("candidate_set_size" in row for row in sweep)


def test_report_confirms_persisted_threshold_config_matches_selected_sweep():
    report = build_error_analysis_report()

    alignment = report["threshold_config_alignment"]
    persisted = report["persisted_threshold_config"]

    assert alignment["passed"] is True
    assert alignment["config_path"] == "configs/tuning/selected_thresholds.json"
    assert alignment["mismatches"] == []
    assert persisted["tuned_on"] == "data/training/splits/dev.jsonl"
    assert persisted["official_test_usage"] == "forbidden"
    assert persisted["candidate_linking"]["diagnosis"]["threshold"] == 0.5
    assert persisted["candidate_linking"]["medication"]["threshold"] == 0.8


def test_final_pipeline_report_executes_the_versioned_us016_config():
    report = build_error_analysis_report(pipeline="final")

    assert report["passed"] is True
    assert report["pipeline"] == "final"
    assert report["score_after"]["final_score"] == 1.0
    executed = report["executed_final_configuration"]
    assert executed["selected_configuration"] == "A"
    assert executed["modes"] == {
        "extraction": "rule",
        "assertion": "rule",
        "candidate_linking": "alias",
        "reranker": "none",
    }
    assert executed["execution_status"] == "completed"
    assert len(executed["sha256"]) == 64


def test_report_fails_when_persisted_threshold_config_drifts(tmp_path):
    drifted_config = tmp_path / "selected_thresholds.json"
    drifted_config.write_text(
        json.dumps(
            {
                "tuned_on": "data/training/splits/dev.jsonl",
                "official_test_usage": "forbidden",
                "selection_policy": (
                    "prefer current default when tied for final_score on internal dev"
                ),
                "candidate_linking": {
                    "diagnosis": {
                        "terminology": "icd10",
                        "threshold": 0.75,
                        "max_candidates": 5,
                        "retrieval_threshold": 0.25,
                    },
                    "medication": {
                        "terminology": "rxnorm",
                        "threshold": 0.8,
                        "max_candidates": 3,
                        "retrieval_threshold": 0.25,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    report = build_error_analysis_report(selected_threshold_config=drifted_config)

    assert report["passed"] is False
    assert report["threshold_config_alignment"]["passed"] is False
    assert "diagnosis.threshold" in report["threshold_config_alignment"]["mismatches"][0]


def test_strict_icd_threshold_experiment_records_worse_direction():
    report = build_error_analysis_report()

    strict_icd = [
        row
        for row in report["threshold_sweep"]
        if row["thresholds"]["icd10"] == 0.75 and row["thresholds"]["rxnorm"] == 0.8
    ][0]

    assert strict_icd["candidates_score"] == 0.8
    assert strict_icd["final_score"] == 0.92
    assert strict_icd["final_score"] < report["score_after"]["final_score"]
    assert report["change_log"][1]["experiment"] == "strict_icd_threshold"


def test_tuning_scope_leakage_guard_passes_for_default_config():
    report = check_test_set_leakage("data/training", scope="tuning")

    assert report.passed
    assert report.official_references == 0
    assert report.references_checked >= 1


def test_tuning_scope_leakage_guard_blocks_official_test_labels(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "official_test_path_patterns": ["test/input/*.txt"],
                "official_test_allowlist": [],
                "manual_annotation_inputs": [],
                "splits": {},
                "configs": [
                    {
                        "path": "configs/tuning.json",
                        "purpose": "threshold_tuning",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "configs" / "tuning.json").write_text(
        json.dumps(
            {
                "purpose": "threshold_tuning",
                "uses_labels": True,
                "input_paths": ["test/input/1.txt"],
            }
        ),
        encoding="utf-8",
    )

    report = check_test_set_leakage(tmp_path, scope="tuning")

    assert not report.passed
    assert "not allowed in labeled data" in str(report.issues[0])
