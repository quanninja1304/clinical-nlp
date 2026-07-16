import json
from pathlib import Path

import pytest

from clinical_nlp.data import (
    DataValidationError,
    check_test_set_leakage,
    validate_training_data,
)
from clinical_nlp.validation.official_schema import ASSERTION_LABELS, OFFICIAL_ENTITY_TYPES


DATA_ROOT = "data/training"


def test_training_data_distribution_covers_required_splits_and_types():
    report = validate_training_data(DATA_ROOT)
    result = report.to_dict()

    assert result["split_counts"] == {
        "audit": 1,
        "dev": 4,
        "seed": 2,
        "silver": 5,
    }
    for entity_type in OFFICIAL_ENTITY_TYPES:
        assert result["entity_type_counts"][entity_type] >= 1
        assert result["gold_entity_type_counts"][entity_type] >= 1
    assert result["structure_summary"]["template_like_records"]["seed"] == 2
    assert result["structure_summary"]["template_like_records"]["dev"] == 3
    assert result["structure_summary"]["template_like_records"]["silver"] == 5
    assert result["training_entity_type_counts"] == {
        OFFICIAL_ENTITY_TYPES[0]: 6,
        OFFICIAL_ENTITY_TYPES[1]: 4,
        OFFICIAL_ENTITY_TYPES[2]: 4,
        OFFICIAL_ENTITY_TYPES[3]: 3,
        OFFICIAL_ENTITY_TYPES[4]: 4,
    }


def test_training_data_covers_assertions_and_candidate_labels():
    report = validate_training_data(DATA_ROOT)
    result = report.to_dict()

    for label in ASSERTION_LABELS:
        assert result["assertion_counts"][label] >= 1
        assert result["gold_assertion_counts"][label] >= 1
    assert result["candidate_entity_counts"][OFFICIAL_ENTITY_TYPES[3]] >= 2
    assert result["candidate_entity_counts"][OFFICIAL_ENTITY_TYPES[4]] >= 2
    assert result["gold_candidate_entity_counts"][OFFICIAL_ENTITY_TYPES[3]] >= 2
    assert result["gold_candidate_entity_counts"][OFFICIAL_ENTITY_TYPES[4]] >= 2


def test_training_data_keeps_silver_and_exploratory_records_separate():
    report = validate_training_data(DATA_ROOT)
    result = report.to_dict()

    assert result["label_status_counts"]["gold"] == 6
    assert result["label_status_counts"]["silver"] == 5
    assert result["label_status_counts"]["exploratory"] == 1
    assert result["known_silver_label_failure_modes"]


def test_public_input_zip_audit_is_documented_without_labels():
    report = validate_training_data(DATA_ROOT)
    result = report.to_dict()
    audit = result["public_test_audit"]

    assert audit["source_zip"].endswith("input.zip")
    assert audit["zip_layout"] == "input/1.txt..input/100.txt"
    assert audit["file_count"] == 100
    assert audit["numbered_header_files"] == 98
    assert audit["length_chars"]["min"] == 136
    assert audit["length_chars"]["max"] == 4428
    assert "unlabeled audit" in audit["allowed_usage"]
    assert "tuning" in audit["forbidden_usage"]


def test_ner_training_config_is_registered_and_uses_seed_silver_only():
    manifest = json.loads(
        Path(DATA_ROOT, "manifest.json").read_text(encoding="utf-8")
    )
    config_entry = {
        "path": "configs/ner_training.json",
        "purpose": "training",
    }
    assert config_entry in manifest["configs"]

    config = json.loads(
        Path(DATA_ROOT, config_entry["path"]).read_text(encoding="utf-8")
    )
    assert config["train_splits"] == ["seed", "silver"]
    assert config["input_paths"] == [
        "data/training/splits/seed.jsonl",
        "data/training/splits/silver.jsonl",
    ]
    assert config["eval_split"] == "dev"
    assert config["base_model"] == "distilbert-base-multilingual-cased"
    assert config["output_dir"] == "models/us013-neural-ner/checkpoint-final"
    assert config["official_test_usage"] == "forbidden"


def test_silver_records_cannot_satisfy_seed_dev_gold_coverage(tmp_path):
    _write_training_manifest(tmp_path)
    gold_text = (
        "1. Tien su\n"
        "Me co dai thao duong. Tien su dau dau. Khong sot. NEUT%: 76,4."
    )
    silver_text = "1. Thuoc\nDung aspirin."
    _write_jsonl(
        tmp_path / "splits" / "seed.jsonl",
        [
            _record(
                "seed-001",
                "seed",
                gold_text,
                [
                    _entity(gold_text, "dai thao duong", OFFICIAL_ENTITY_TYPES[3], ["isFamily"], ["E11"]),
                    _entity(gold_text, "dau dau", OFFICIAL_ENTITY_TYPES[0], ["isHistorical"]),
                    _entity(gold_text, "sot", OFFICIAL_ENTITY_TYPES[0], ["isNegated"]),
                    _entity(gold_text, "NEUT%", OFFICIAL_ENTITY_TYPES[1]),
                    _entity(gold_text, "76,4", OFFICIAL_ENTITY_TYPES[2]),
                ],
            )
        ],
    )
    _write_jsonl(tmp_path / "splits" / "dev.jsonl", [])
    _write_jsonl(
        tmp_path / "splits" / "silver.jsonl",
        [
            _record(
                "silver-001",
                "silver",
                silver_text,
                [
                    _entity(silver_text, "aspirin", OFFICIAL_ENTITY_TYPES[4], [], ["1191"]),
                ],
                label_status="silver",
            )
        ],
    )
    _write_jsonl(tmp_path / "splits" / "audit.jsonl", [])

    with pytest.raises(DataValidationError) as exc_info:
        validate_training_data(tmp_path)

    message = str(exc_info.value)
    assert "seed/dev gold data missing entity type coverage" in message
    assert "seed/dev gold data missing medication candidate labels" in message


def test_default_leakage_guard_allows_public_zip_audit_only():
    report = check_test_set_leakage(DATA_ROOT)

    assert report.passed
    assert report.official_references == 1
    assert report.references_checked > 0


def test_default_leakage_guard_llm_adapter_scope_is_clean():
    report = check_test_set_leakage(DATA_ROOT, scope="llm_adapter")

    assert report.passed
    assert report.official_references == 1
    assert report.references_checked > 0


def test_default_leakage_guard_stress_eval_scope_is_clean():
    report = check_test_set_leakage(DATA_ROOT, scope="stress_eval")

    assert report.passed
    assert report.official_references == 0
    assert report.references_checked == 3


def test_leakage_guard_fails_seed_official_test_path(tmp_path):
    _write_manifest(
        tmp_path,
        splits={
            "seed": {"path": "seed.jsonl", "purpose": "manual_annotation"},
        },
    )
    _write_jsonl(
        tmp_path / "seed.jsonl",
        [
            {
                "input_path": "input/1.txt",
                "label_status": "gold",
                "entities": [{"text": "x"}],
            }
        ],
    )

    report = check_test_set_leakage(tmp_path)

    assert not report.passed
    assert "not allowed in labeled data" in str(report.issues[0])


def test_leakage_guard_allows_unlabeled_audit_with_allowlist(tmp_path):
    _write_manifest(
        tmp_path,
        splits={"audit": {"path": "audit.jsonl", "purpose": "audit"}},
        allowlist=[
            {
                "path_pattern": "test/input/*.txt",
                "scope": "audit",
                "split": "audit",
                "reason": "unlabeled crash/style audit only",
            },
            {
                "path_pattern": "*input.zip::input/*.txt",
                "scope": "audit",
                "split": "audit",
                "reason": "unlabeled public zip audit only",
            }
        ],
    )
    _write_jsonl(
        tmp_path / "audit.jsonl",
        [
            {
                "input_path": "D:/REsearch/vtar/input.zip::input/1.txt",
                "label_status": "exploratory",
                "entities": [],
            }
        ],
    )

    report = check_test_set_leakage(tmp_path)

    assert report.passed
    assert report.official_references == 1


def test_leakage_guard_requires_allowlist_for_audit_official_path(tmp_path):
    _write_manifest(
        tmp_path,
        splits={"audit": {"path": "audit.jsonl", "purpose": "audit"}},
    )
    _write_jsonl(
        tmp_path / "audit.jsonl",
        [
            {
                "input_path": "D:/REsearch/vtar/input.zip::input/1.txt",
                "label_status": "exploratory",
                "entities": [],
            }
        ],
    )

    report = check_test_set_leakage(tmp_path)

    assert not report.passed
    assert "requires explicit allowlist" in str(report.issues[0])


def test_leakage_guard_fails_training_config_official_test_path(tmp_path):
    _write_manifest(
        tmp_path,
        configs=[{"path": "training.json", "purpose": "training"}],
    )
    (tmp_path / "training.json").write_text(
        json.dumps(
            {
                "purpose": "training",
                "uses_labels": True,
                "input_paths": ["input.zip::input/1.txt"],
            }
        ),
        encoding="utf-8",
    )

    report = check_test_set_leakage(tmp_path, scope="training")

    assert not report.passed
    assert "not allowed in labeled data" in str(report.issues[0])


def _write_manifest(tmp_path, *, splits=None, configs=None, allowlist=None):
    manifest = {
        "official_test_path_patterns": [
            "input/*.txt",
            "*/input/*.txt",
            "input.zip::input/*.txt",
            "*input.zip::input/*.txt",
            "test/input/*.txt",
            "*/test/input/*.txt",
        ],
        "official_test_allowlist": [] if allowlist is None else allowlist,
        "manual_annotation_inputs": [],
        "splits": {} if splits is None else splits,
        "configs": [] if configs is None else configs,
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )


def _write_training_manifest(tmp_path):
    (tmp_path / "splits").mkdir()
    manifest = {
        "schema_version": "clinical-nlp-data-v1",
        "terminology_root": str(Path("data/terminology/minimal").resolve()),
        "official_test_path_patterns": [
            "input/*.txt",
            "*input.zip::input/*.txt",
        ],
        "official_test_allowlist": [],
        "manual_annotation_inputs": [],
        "splits": {
            "seed": {"path": "splits/seed.jsonl", "purpose": "manual_annotation"},
            "dev": {"path": "splits/dev.jsonl", "purpose": "threshold_tuning"},
            "silver": {"path": "splits/silver.jsonl", "purpose": "training"},
            "audit": {"path": "splits/audit.jsonl", "purpose": "audit"},
        },
        "configs": [],
        "generation_commands": ["synthetic unit-test fixture"],
        "known_silver_label_failure_modes": ["silver is not gold coverage"],
        "public_test_audit": {
            "source_zip": "D:/REsearch/vtar/input.zip",
            "zip_layout": "input/1.txt..input/100.txt",
            "file_count": 100,
            "length_chars": {"min": 136, "max": 4428, "mean": 1323.4},
            "numbered_header_files": 98,
            "allowed_usage": "unlabeled audit only",
            "forbidden_usage": "training and tuning",
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _record(record_id, split, text, entities, *, label_status="gold"):
    return {
        "id": record_id,
        "split": split,
        "text": text,
        "input_path": f"data/training/raw/{record_id}.txt",
        "label_status": label_status,
        "source": {
            "name": "unit_test_fixture",
            "license": "project-internal synthetic",
            "generation_command": "unit-test generated fixture",
        },
        "entities": entities,
    }


def _entity(text, value, entity_type, assertions=None, candidates=None):
    start = text.index(value)
    return {
        "text": value,
        "position": [start, start + len(value)],
        "type": entity_type,
        "assertions": [] if assertions is None else assertions,
        "candidates": [] if candidates is None else candidates,
    }


def _write_jsonl(path, records):
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )
