import math

import pytest

from clinical_nlp.linking.candidate_set import DIAGNOSIS, MEDICATION
from clinical_nlp.linking.metrics import (
    evaluate_candidate_linking,
    evaluate_ranking_metrics,
)
from clinical_nlp.terminology import ICD10, RXNORM


def _entity(start, end, entity_type, candidates):
    return {
        "text": "x" * (end - start),
        "position": [start, end],
        "type": entity_type,
        "assertions": [],
        "candidates": candidates,
    }


def _key(entity):
    start, end = entity["position"]
    return int(start), int(end), str(entity["type"])


def test_ranking_metrics_report_multilabel_recall_mrr_and_ndcg_per_terminology():
    icd_multilabel = _entity(0, 2, DIAGNOSIS, ["A", "C"])
    icd_single = _entity(4, 5, DIAGNOSIS, ["E"])
    rxnorm_single = _entity(0, 1, MEDICATION, ["R"])
    records = [
        {"id": "d2", "entities": [rxnorm_single]},
        {"id": "d1", "entities": [icd_single, icd_multilabel]},
    ]
    pools = {
        "d1": {
            _key(icd_multilabel): ["B", "A", "D", "C"],
            _key(icd_single): ["E"],
        },
        "d2": {_key(rxnorm_single): ["X", "R"]},
    }

    report = evaluate_ranking_metrics(records, pools)

    multi_ndcg = (
        (1 / math.log2(3)) + (1 / math.log2(5))
    ) / (1 + (1 / math.log2(3)))
    icd = report["per_terminology"][ICD10]
    assert icd["items"] == 2
    assert icd["gold_code_count"] == 3
    assert icd["recall_at_1"] == pytest.approx(1 / 3)
    assert icd["recall_at_3"] == pytest.approx(2 / 3)
    assert icd["recall_at_5"] == 1.0
    assert icd["mrr_at_5"] == pytest.approx(0.75)
    assert icd["ndcg_at_5"] == pytest.approx((multi_ndcg + 1) / 2)

    rxnorm = report["per_terminology"][RXNORM]
    assert rxnorm == {
        "items": 1,
        "gold_code_count": 1,
        "recall_at_1": 0.0,
        "recall_at_3": 1.0,
        "recall_at_5": 1.0,
        "mrr_at_5": 0.5,
        "ndcg_at_5": pytest.approx(1 / math.log2(3)),
    }

    overall = report["overall"]
    assert overall["items"] == 3
    assert overall["gold_code_count"] == 4
    assert overall["recall_at_1"] == 0.25
    assert overall["recall_at_3"] == 0.75
    assert overall["recall_at_5"] == 1.0
    assert overall["mrr_at_5"] == pytest.approx(2 / 3)
    assert overall["ndcg_at_5"] == pytest.approx(
        (multi_ndcg + 1 + (1 / math.log2(3))) / 3
    )


def test_empty_ranked_pool_penalizes_every_nonempty_gold_code():
    diagnosis = _entity(0, 3, DIAGNOSIS, ["A", "B"])
    records = [{"id": "empty-pool", "entities": [diagnosis]}]

    report = evaluate_ranking_metrics(records, {"empty-pool": {}})

    assert report["overall"] == {
        "items": 1,
        "gold_code_count": 2,
        "recall_at_1": 0.0,
        "recall_at_3": 0.0,
        "recall_at_5": 0.0,
        "mrr_at_5": 0.0,
        "ndcg_at_5": 0.0,
    }
    assert report["per_terminology"][ICD10] == report["overall"]


def test_empty_evaluation_uses_existing_perfect_empty_metric_convention():
    report = evaluate_ranking_metrics([], {})

    expected = {
        "items": 0,
        "gold_code_count": 0,
        "recall_at_1": 1.0,
        "recall_at_3": 1.0,
        "recall_at_5": 1.0,
        "mrr_at_5": 1.0,
        "ndcg_at_5": 1.0,
    }
    assert report["overall"] == expected
    assert report["per_terminology"] == {
        ICD10: expected,
        RXNORM: expected,
    }


def test_ranking_metrics_are_deterministic_and_deduplicate_pool_codes():
    diagnosis = _entity(0, 1, DIAGNOSIS, ["A"])
    medication = _entity(2, 3, MEDICATION, ["R"])
    first_records = [
        {"id": "b", "entities": [medication]},
        {"id": "a", "entities": [diagnosis]},
    ]
    pools = {
        "a": {_key(diagnosis): ["X", "X", "A"]},
        "b": {_key(medication): ["R", "R"]},
    }

    first = evaluate_ranking_metrics(first_records, pools)
    second = evaluate_ranking_metrics(list(reversed(first_records)), pools)

    assert first == second
    assert first["per_terminology"][ICD10]["mrr_at_5"] == 0.5
    assert first["per_terminology"][ICD10]["ndcg_at_5"] == pytest.approx(
        1 / math.log2(3)
    )


def test_candidate_linking_report_includes_the_same_ranking_diagnostics():
    diagnosis = _entity(0, 1, DIAGNOSIS, ["A"])
    records = [{"id": "d", "entities": [diagnosis]}]
    pools = {"d": {_key(diagnosis): ["B", "A"]}}
    predictions = {"d": [dict(diagnosis)]}

    report = evaluate_candidate_linking(records, predictions, pools)

    assert report["ranking_metrics"] == evaluate_ranking_metrics(records, pools)
