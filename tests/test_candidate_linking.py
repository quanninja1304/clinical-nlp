from dataclasses import replace

from clinical_nlp.assertions import RuleBasedAssertionPredictor
from clinical_nlp.extraction import build_default_extractor
from clinical_nlp.extraction.metrics import load_gold_records
from clinical_nlp.linking import CandidateSetLinker, evaluate_candidate_linking
from clinical_nlp.linking.candidate_set import DEFAULT_TYPE_CONFIGS
from clinical_nlp.terminology import ICD10, IndexedName, TerminologyIndex
from clinical_nlp.validation.official_schema import OFFICIAL_ENTITY_TYPES, validate_file_payload


SYMPTOM = OFFICIAL_ENTITY_TYPES[0]
LAB_NAME = OFFICIAL_ENTITY_TYPES[1]
DIAGNOSIS = OFFICIAL_ENTITY_TYPES[3]
MEDICATION = OFFICIAL_ENTITY_TYPES[4]


def _entity(text, start, end, entity_type, assertions=None, candidates=None):
    return {
        "text": text[start:end],
        "position": [start, end],
        "type": entity_type,
        "assertions": [] if assertions is None else assertions,
        "candidates": [] if candidates is None else candidates,
    }


def _entity_key(entity):
    start, end = entity["position"]
    return int(start), int(end), str(entity["type"])


def test_links_diagnosis_to_icd10_and_medication_to_rxnorm_only():
    linker = CandidateSetLinker()
    text = "Chan doan viem phoi, dung aspirin va dau dau."
    entities = [
        _entity(text, text.index("viem phoi"), text.index("viem phoi") + 9, DIAGNOSIS),
        _entity(text, text.index("aspirin"), text.index("aspirin") + 7, MEDICATION),
        _entity(text, text.index("dau dau"), text.index("dau dau") + 7, SYMPTOM),
    ]

    linked = linker.link(text, entities)

    assert linked[0]["candidates"] == ["J18"]
    assert linked[1]["candidates"] == ["1191"]
    assert linked[2]["candidates"] == []
    validate_file_payload(linked, raw_text=text)


def test_medication_spans_with_dosage_route_frequency_link_to_rxnorm():
    linker = CandidateSetLinker()
    text = "Dung aspirin 325mg hang ngay va Chlorpheniramine 4mg po bid."
    aspirin = "aspirin 325mg hang ngay"
    chlorpheniramine = "Chlorpheniramine 4mg po bid"
    entities = [
        _entity(text, text.index(aspirin), text.index(aspirin) + len(aspirin), MEDICATION),
        _entity(
            text,
            text.index(chlorpheniramine),
            text.index(chlorpheniramine) + len(chlorpheniramine),
            MEDICATION,
        ),
    ]

    linked = linker.link(text, entities)

    assert linked[0]["text"] == aspirin
    assert linked[0]["candidates"] == ["1191"]
    assert linked[1]["text"] == chlorpheniramine
    assert linked[1]["candidates"] == ["360047"]


def test_official_task_gerd_phrase_returns_deterministic_multi_code_candidates():
    linker = CandidateSetLinker()
    text = "Chan doan benh trao nguoc da day - thuc quan."
    diagnosis = "benh trao nguoc da day - thuc quan"
    entity = _entity(text, text.index(diagnosis), text.index(diagnosis) + len(diagnosis), DIAGNOSIS)

    linked = linker.link(text, [entity])

    assert linked[0]["candidates"] == ["K21.0", "K21.9"]


def test_lab_and_symptom_entities_always_receive_empty_candidates():
    linker = CandidateSetLinker()
    text = "NEUT% dau dau aspirin"
    entities = [
        _entity(text, text.index("NEUT%"), text.index("NEUT%") + 5, LAB_NAME),
        _entity(text, text.index("dau dau"), text.index("dau dau") + 7, SYMPTOM),
    ]

    linked = linker.link(text, entities)

    assert [entity["candidates"] for entity in linked] == [[], []]


def test_multi_code_diagnosis_sorts_by_score_then_code():
    linker = CandidateSetLinker()
    text = "Chan doan viem phoi dau dau."
    start = text.index("viem phoi")
    entities = [_entity(text, start, start + len("viem phoi dau dau"), DIAGNOSIS)]

    linked = linker.link(text, entities)

    assert linked[0]["candidates"] == ["J18", "R51"]


def test_duplicate_terminology_entries_keep_one_best_scored_candidate():
    index = TerminologyIndex(
        terminology=ICD10,
        terms_by_code={},
        entries_by_normalized_text={
            "pneumonia": (
                IndexedName(
                    terminology=ICD10,
                    code="J18",
                    text="Pneumonia",
                    normalized_text="pneumonia",
                    kind="synonym",
                    provenance="fixture",
                ),
            ),
            "pneumonia unspecified organism": (
                IndexedName(
                    terminology=ICD10,
                    code="J18",
                    text="Pneumonia, unspecified organism",
                    normalized_text="pneumonia unspecified organism",
                    kind="preferred",
                    provenance="fixture",
                ),
            ),
        },
    )
    configs = dict(DEFAULT_TYPE_CONFIGS)
    configs[DIAGNOSIS] = replace(configs[DIAGNOSIS], threshold=0.25)
    linker = CandidateSetLinker(indexes={ICD10: index}, configs=configs)
    text = "Chan doan pneumonia."
    start = text.index("pneumonia")
    entity = _entity(text, start, start + len("pneumonia"), DIAGNOSIS)

    final_candidates = linker.final_candidates(entity)
    retrieval_pool = linker.retrieval_pool(entity)
    linked = linker.link(text, [entity])

    assert linked[0]["candidates"] == ["J18"]
    assert [candidate.code for candidate in final_candidates] == ["J18"]
    assert [candidate.code for candidate in retrieval_pool] == ["J18"]
    assert final_candidates[0].score == 1.0
    assert final_candidates[0].evidence == "synonym:Pneumonia"


def test_separate_thresholds_and_max_candidate_counts_are_respected():
    configs = dict(DEFAULT_TYPE_CONFIGS)
    configs[DIAGNOSIS] = replace(configs[DIAGNOSIS], threshold=0.5, max_candidates=1)
    configs[MEDICATION] = replace(configs[MEDICATION], threshold=1.01, max_candidates=3)
    linker = CandidateSetLinker(configs=configs)
    text = "Chan doan viem phoi dau dau, dung aspirin."
    entities = [
        _entity(text, text.index("viem phoi"), text.index("dau dau") + 7, DIAGNOSIS),
        _entity(text, text.index("aspirin"), text.index("aspirin") + 7, MEDICATION),
    ]

    linked = linker.link(text, entities)

    assert linked[0]["candidates"] == ["J18"]
    assert linked[1]["candidates"] == []


def test_preserves_assertions_and_entity_offsets():
    linker = CandidateSetLinker()
    text = "Tien su dung aspirin."
    start = text.index("aspirin")
    entity = _entity(text, start, start + 7, MEDICATION, assertions=["isHistorical"])

    linked = linker.link(text, [entity])

    assert linked[0]["text"] == "aspirin"
    assert linked[0]["position"] == [start, start + 7]
    assert linked[0]["assertions"] == ["isHistorical"]
    assert linked[0]["candidates"] == ["1191"]
    assert entity["candidates"] == []


def test_retrieval_pool_recall_is_reported_separately_from_final_set_quality():
    configs = dict(DEFAULT_TYPE_CONFIGS)
    configs[DIAGNOSIS] = replace(configs[DIAGNOSIS], threshold=0.75)
    linker = CandidateSetLinker(configs=configs)
    text = "Chan doan viem phoi dau dau."
    start = text.index("viem phoi")
    entity = _entity(text, start, start + len("viem phoi dau dau"), DIAGNOSIS)
    linked = linker.link(text, [entity])
    pools = {"r1": {_entity_key(entity): [item.code for item in linker.retrieval_pool(entity)]}}
    gold = [
        {
            "id": "r1",
            "text": text,
            "entities": [
                {
                    **entity,
                    "candidates": ["J18", "R51"],
                }
            ],
        }
    ]

    report = evaluate_candidate_linking(gold, {"r1": linked}, pools)

    assert linked[0]["candidates"] == []
    assert report["candidate_set_jaccard"] == 0.0
    assert report["retrieval_pool_recall"] == 1.0
    assert report["per_terminology"]["icd10"]["final_gold_recall"] == 0.0


def test_seed_dev_candidate_pipeline_matches_gold_fixture():
    extractor = build_default_extractor()
    assertion_predictor = RuleBasedAssertionPredictor()
    linker = CandidateSetLinker()
    records = load_gold_records(splits=("seed", "dev"))
    predictions = {}
    pools = {}
    for record in records:
        text = str(record["text"])
        asserted = assertion_predictor.predict(text, extractor.extract(text))
        pools[str(record["id"])] = {
            _entity_key(entity): [item.code for item in linker.retrieval_pool(entity)]
            for entity in asserted
        }
        predictions[str(record["id"])] = linker.link(text, asserted)

    report = evaluate_candidate_linking(records, predictions, pools)

    assert report["candidate_set_jaccard"] == 1.0
    assert report["retrieval_pool_recall"] == 1.0
    assert report["per_terminology"]["icd10"]["candidate_set_jaccard"] == 1.0
    assert report["per_terminology"]["rxnorm"]["candidate_set_jaccard"] == 1.0
    assert report["mismatches"]["count"] == 0
