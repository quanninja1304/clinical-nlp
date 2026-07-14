import json
from types import SimpleNamespace

from scripts.verify import check_us017
from scripts.verify import eval_candidate_linking as eval_module


def test_us017_cross_encoder_uses_dev_by_default_and_rejects_audit():
    assert eval_module._evaluation_splits(None, method="cross_encoder") == ("dev",)
    assert eval_module._evaluation_splits(None, method="alias") == ("seed", "dev")

    try:
        eval_module._evaluation_splits("audit", method="cross_encoder")
    except eval_module.EvaluationSetupError as error:
        assert "permits labeled seed/dev/silver only" in str(error)
    else:
        raise AssertionError("audit data must not be accepted for scored reranking")


def test_strict_cross_encoder_eval_rejects_alias_fallback_flag(capsys):
    returncode = eval_module.main(
        ["--method", "cross_encoder", "--allow-alias-fallback"]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.err)

    assert returncode == 2
    assert captured.out == ""
    assert payload["error"]["code"] == "cross_encoder_alias_fallback_forbidden"


def test_llm_comparison_reports_controlled_us014_blocker_without_metrics(
    tmp_path,
    capsys,
):
    returncode = eval_module.main(
        [
            "--method",
            "llm_vs_cross_encoder",
            "--cross-encoder-model-path",
            str(tmp_path / "missing"),
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert returncode == 2
    assert captured.err == ""
    assert payload["status"] == "blocked"
    assert payload["comparison_completed"] is False
    assert payload["blocker"]["code"] == "us014_llm_rerank_unavailable"
    assert payload["llm"] == {
        "available": False,
        "metrics": None,
        "substitute_model_used": False,
    }
    assert payload["ensemble"]["metrics"] is None


def test_cross_encoder_eval_marks_real_arm_exercised_with_shared_pool(
    monkeypatch,
    capsys,
):
    pool_linker = SimpleNamespace(
        fallback_reasons={},
        status_report=lambda: {
            "requested_method": "combined",
            "effective_method": "combined",
            "per_terminology": {},
            "fallback_reasons": {},
        },
    )

    class FakeScorer:
        model_id = "fixture-us017"

        def __init__(self, *args, **kwargs):
            del args, kwargs

        def runtime_metadata(self):
            return {
                "model_id": self.model_id,
                "parameter_count": 10,
                "uses_external_api": False,
            }

        def score(self, pairs):
            return [1.0] * len(pairs)

    def fake_link(records, entities_by_id, *, pool_linker, reranker):
        del entities_by_id, pool_linker, reranker
        predictions = {
            str(record["id"]): [dict(entity) for entity in record.get("entities", [])]
            for record in records
        }
        pools = _gold_pools(records)
        return predictions, pools, pools

    monkeypatch.setattr(
        eval_module,
        "_build_linker",
        lambda **kwargs: (
            pool_linker,
            "combined",
            {"used": False, "reason": None},
        ),
    )
    monkeypatch.setattr(eval_module, "LocalCrossEncoderScorer", FakeScorer)
    monkeypatch.setattr(eval_module, "_link_cross_encoder_records", fake_link)

    returncode = eval_module.main(["--method", "cross_encoder"])
    captured = capsys.readouterr()
    report = json.loads(captured.out)

    assert returncode == 0
    assert captured.err == ""
    assert report["dataset"]["splits"] == ["dev"]
    assert report["effective_method"] == "cross_encoder"
    assert report["acceptance"]["requested_method_exercised"] is True
    assert report["official_score_simulator"]["overall"]["candidates_score"] == 1.0
    assert report["cross_encoder_runtime"]["pool_method"] == "combined"


def test_check_us017_accepts_only_exact_controlled_blocker(monkeypatch, capsys):
    payload = {
        "status": "blocked",
        "comparison_completed": False,
        "blocker": {"code": "us014_llm_rerank_unavailable"},
        "llm": {"metrics": None, "substitute_model_used": False},
    }
    completed = SimpleNamespace(
        returncode=2,
        stdout=json.dumps(payload),
        stderr="",
    )
    monkeypatch.setattr(check_us017.subprocess, "run", lambda *args, **kwargs: completed)

    assert check_us017._verify_expected_us014_blocker(("python", "fake.py")) == 0
    assert "no LLM metrics were fabricated" in capsys.readouterr().out


def _gold_pools(records):
    pools = {}
    for record in records:
        by_entity = {}
        for entity in record.get("entities", []):
            candidates = list(entity.get("candidates", []))
            if not candidates:
                continue
            start, end = entity["position"]
            by_entity[(int(start), int(end), str(entity["type"]))] = candidates
        pools[str(record["id"])] = by_entity
    return pools
