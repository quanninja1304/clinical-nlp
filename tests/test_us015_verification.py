import json
from types import SimpleNamespace

import pytest

from clinical_nlp.data import check_test_set_leakage
from clinical_nlp.linking.candidate_set import DEFAULT_TYPE_CONFIGS
from clinical_nlp.validation.official_schema import OFFICIAL_ENTITY_TYPES
from scripts.verify import eval_candidate_linking as eval_module
from scripts.verify.eval_candidate_linking import (
    EvaluationSetupError,
    _build_linker,
    _official_candidates_report,
    main as eval_candidate_linking_main,
)
from scripts.verify.calibrate_embedding_thresholds import select_threshold


DIAGNOSIS = OFFICIAL_ENTITY_TYPES[3]
MEDICATION = OFFICIAL_ENTITY_TYPES[4]


def _entity(text, start, end, entity_type, candidates):
    return {
        "text": text[start:end],
        "position": [start, end],
        "type": entity_type,
        "assertions": [],
        "candidates": candidates,
    }


def test_official_candidates_report_is_weighted_overall_and_per_type():
    text = "viem phoi aspirin"
    diagnosis = _entity(text, 0, 9, DIAGNOSIS, ["J18", "R51"])
    medication = _entity(text, 10, 17, MEDICATION, ["1191"])
    records = [{"id": "r1", "text": text, "entities": [diagnosis, medication]}]
    predictions = {
        "r1": [
            {**diagnosis, "candidates": ["J18"]},
            {**medication, "candidates": []},
        ]
    }

    report = _official_candidates_report(records, predictions)

    assert report["component"] == "candidates_score"
    assert report["overall"]["candidates_score"] == pytest.approx(1 / 3)
    assert report["overall"]["candidate_weight"] == 3
    assert report["per_type"][DIAGNOSIS]["candidates_score"] == 0.5
    assert report["per_type"][MEDICATION]["candidates_score"] == 0.0


def test_embedding_eval_rejects_missing_artifacts_without_explicit_fallback(tmp_path):
    with pytest.raises(EvaluationSetupError, match="embedding artifacts are missing"):
        _build_linker(
            requested_method="embedding",
            terminology_indexes={},
            embedding_model_path=tmp_path / "missing-model",
            embedding_index_root=tmp_path / "missing-indexes",
            device="cpu",
            batch_size=2,
            max_length=16,
            allow_alias_fallback=False,
        )


def test_embedding_eval_cli_reports_machine_readable_artifact_error(tmp_path, capsys):
    returncode = eval_candidate_linking_main(
        [
            "--method",
            "embedding",
            "--embedding-model-path",
            str(tmp_path / "missing-model"),
            "--embedding-index-root",
            str(tmp_path / "missing-indexes"),
        ]
    )
    captured = capsys.readouterr()
    error = json.loads(captured.err)

    assert returncode == 2
    assert captured.out == ""
    assert error["status"] == "error"
    assert error["requested_method"] == "embedding"
    assert error["error"]["code"] == "embedding_artifacts_unavailable"


def test_embedding_eval_marks_explicit_alias_fallback(tmp_path):
    _, effective_method, fallback = _build_linker(
        requested_method="combined",
        terminology_indexes={},
        embedding_model_path=tmp_path / "missing-model",
        embedding_index_root=tmp_path / "missing-indexes",
        device="cpu",
        batch_size=2,
        max_length=16,
        allow_alias_fallback=True,
    )

    assert effective_method == "alias"
    assert fallback["used"] is True
    assert "missing-model" in fallback["reason"]


def test_embedding_eval_rejects_linker_runtime_fallback(monkeypatch, capsys):
    embedding_linker = object()
    fallback_reasons = {"icd10": "embedding query failed"}
    monkeypatch.setattr(
        eval_module,
        "_build_linker",
        lambda **kwargs: (embedding_linker, "embedding", {"used": False, "reason": None}),
    )
    monkeypatch.setattr(
        eval_module,
        "_link_records",
        _fake_perfect_link_records,
    )
    monkeypatch.setattr(
        eval_module,
        "_linker_fallback_reasons",
        lambda linker: fallback_reasons if linker is embedding_linker else {},
    )

    returncode = eval_module.main(["--method", "embedding"])
    captured = capsys.readouterr()
    error = json.loads(captured.err)

    assert returncode == 2
    assert captured.out == ""
    assert error["error"]["code"] == "implicit_alias_fallback"


def test_explicit_runtime_fallback_reruns_pure_alias(monkeypatch, capsys):
    embedding_linker = object()
    alias_linker = SimpleNamespace(configs=DEFAULT_TYPE_CONFIGS)
    link_calls = []

    monkeypatch.setattr(
        eval_module,
        "_build_linker",
        lambda **kwargs: (embedding_linker, "combined", {"used": False, "reason": None}),
    )
    monkeypatch.setattr(
        eval_module,
        "CandidateSetLinker",
        lambda *args, **kwargs: alias_linker,
    )
    monkeypatch.setattr(
        eval_module,
        "_linker_fallback_reasons",
        lambda linker: (
            {"rxnorm": "embedding query failed"}
            if linker is embedding_linker
            else {}
        ),
    )

    def fake_link_records(records, entities_by_id, linker):
        link_calls.append(linker)
        return _fake_perfect_link_records(records, entities_by_id, linker)

    monkeypatch.setattr(eval_module, "_link_records", fake_link_records)

    returncode = eval_module.main(
        ["--method", "combined", "--allow-alias-fallback"]
    )
    captured = capsys.readouterr()
    report = json.loads(captured.out)

    assert returncode == 0
    assert captured.err == ""
    assert link_calls[:2] == [embedding_linker, alias_linker]
    assert report["effective_method"] == "alias"
    assert report["fallback"]["used"] is True
    assert report["linker_fallback_reasons"] == {
        "rxnorm": "embedding query failed"
    }


def test_candidate_linking_leakage_scope_checks_labeled_evaluation_configs(tmp_path):
    manifest = {
        "official_test_path_patterns": ["input/*.txt", "*input.zip::input/*.txt"],
        "official_test_allowlist": [],
        "manual_annotation_inputs": [],
        "splits": {},
        "configs": [
            {
                "path": "candidate-linking-eval.json",
                "purpose": "labeled_evaluation",
            }
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "candidate-linking-eval.json").write_text(
        json.dumps(
            {
                "purpose": "labeled_evaluation",
                "uses_labels": True,
                "input_paths": ["input.zip::input/1.txt"],
            }
        ),
        encoding="utf-8",
    )

    report = check_test_set_leakage(tmp_path, scope="candidate_linking")

    assert not report.passed
    assert report.official_references == 1
    assert "not allowed in labeled data" in str(report.issues[0])


def test_embedding_threshold_selection_prefers_configured_value_on_tie():
    rows = [
        {"threshold": 0.6, "candidates_score": 0.8},
        {"threshold": 0.7, "candidates_score": 1.0},
        {"threshold": 0.8, "candidates_score": 1.0},
    ]

    assert select_threshold(rows, preferred=0.8) == 0.8
    assert select_threshold(rows, preferred=0.75) == 0.7


def test_alias_eval_output_is_deterministic_json(capsys):
    args = ["--method", "alias", "--min-jaccard", "0"]

    assert eval_candidate_linking_main(args) == 0
    first = capsys.readouterr()
    assert eval_candidate_linking_main(args) == 0
    second = capsys.readouterr()

    assert first.err == second.err == ""
    report = json.loads(first.out)
    assert report == json.loads(second.out)
    assert report["acceptance"]["requested_method_exercised"] is True
    assert all(report["acceptance"]["per_type_coverage"].values())


def _fake_perfect_link_records(records, entities_by_id, linker):
    del entities_by_id, linker
    predictions = {
        str(record["id"]): [dict(entity) for entity in record.get("entities", [])]
        for record in records
    }
    retrieval_pools = {}
    for record in records:
        record_pools = {}
        for entity in record.get("entities", []):
            if entity.get("type") not in {DIAGNOSIS, MEDICATION}:
                continue
            start, end = entity["position"]
            record_pools[(int(start), int(end), str(entity["type"]))] = list(
                entity.get("candidates", [])
            )
        retrieval_pools[str(record["id"])] = record_pools
    return predictions, retrieval_pools
