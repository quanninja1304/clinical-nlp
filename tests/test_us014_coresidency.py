import json
from pathlib import Path

from scripts.verify import measure_pipeline_coresidency_vram as coresidency


def test_no_flag_defaults_match_registered_local_artifacts():
    args = coresidency._build_parser().parse_args([])

    assert args.ner_model_path == "models/us013-neural-ner/checkpoint-final"
    assert args.embedding_model_path == "models/us015-multilingual-embedding/model"
    assert args.cross_encoder_model_path == (
        "models/us017-cross-encoder/checkpoint-final"
    )
    assert args.llm_model_path == (
        "models/us014-self-hosted-llm/qwen3-4b-instruct-2507"
    )
    assert args.llm_model_name == "Qwen/Qwen3-4B-Instruct-2507"
    assert args.device == "cuda"


def test_missing_llm_artifact_is_controlled_json_exit_two(tmp_path, capsys):
    existing = []
    for component in ("ner", "embedding", "cross"):
        model_path = tmp_path / component
        _write_fake_single_file_artifact(model_path)
        existing.append(model_path)

    missing_llm = tmp_path / "missing-llm"
    returncode = coresidency.main(
        [
            "--ner-model-path",
            str(existing[0]),
            "--embedding-model-path",
            str(existing[1]),
            "--cross-encoder-model-path",
            str(existing[2]),
            "--llm-model-path",
            str(missing_llm),
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.err)

    assert returncode == 2
    assert captured.out == ""
    assert payload["schema_version"] == "clinical-nlp-us014-coresidency-v1"
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "us014_model_artifact_missing"
    assert payload["error"]["component"] == "us014_llm"
    assert str(missing_llm) in payload["error"]["message"]
    assert payload["oom_occurrences"] == 0


def test_sharded_artifact_preflight_reports_missing_shard(tmp_path):
    model_path = tmp_path / "sharded"
    model_path.mkdir()
    (model_path / "config.json").write_text("{}", encoding="utf-8")
    (model_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer": "model-00001-of-00002.safetensors"}}),
        encoding="utf-8",
    )

    try:
        coresidency._require_model_artifact("fixture", model_path)
    except coresidency.CoResidencyBenchmarkError as error:
        assert error.code == "us014_model_artifact_incomplete"
        assert error.component == "fixture"
        assert "model-00001-of-00002.safetensors" in str(error)
    else:
        raise AssertionError("missing model shard must fail preflight")


def test_nvidia_smi_csv_parser_and_percentile():
    rows = coresidency._parse_nvidia_smi_csv(
        "0, NVIDIA GeForce RTX 3090 Ti, 590.44.01, 24564, 8123\n"
    )

    assert rows == [
        {
            "index": 0,
            "name": "NVIDIA GeForce RTX 3090 Ti",
            "driver_version": "590.44.01",
            "memory_total_mib": 24564,
            "memory_used_mib": 8123,
        }
    ]
    assert coresidency._percentile([1.0, 2.0, 3.0, 4.0], 0.95) == 4.0


def _write_fake_single_file_artifact(path: Path) -> None:
    path.mkdir()
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"fixture")
