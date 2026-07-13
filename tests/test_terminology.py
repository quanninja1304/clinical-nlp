from pathlib import Path

import pytest

from clinical_nlp.terminology import (
    TerminologyError,
    build_default_terminology_indexes,
    build_terminology_index,
    load_terminology,
    normalize_term_text,
)


RESOURCE_ROOT = Path("data/terminology/minimal")


def test_icd10_terms_parse_code_preferred_name_and_synonyms():
    terms = load_terminology(
        "icd10",
        RESOURCE_ROOT / "icd10_terms.tsv",
        aliases_path=RESOURCE_ROOT / "aliases.tsv",
    )

    diabetes = next(term for term in terms if term.code == "E11")

    assert diabetes.preferred_name == "Type 2 diabetes mellitus"
    assert "T2DM" in diabetes.synonyms
    assert diabetes.source == "ICD-10 local minimal fixture"


def test_rxnorm_terms_parse_code_preferred_name_and_synonyms():
    terms = load_terminology(
        "rxnorm",
        RESOURCE_ROOT / "rxnorm_terms.tsv",
        aliases_path=RESOURCE_ROOT / "aliases.tsv",
    )

    acetaminophen = next(term for term in terms if term.code == "161")

    assert acetaminophen.preferred_name == "Acetaminophen"
    assert "Paracetamol" in acetaminophen.synonyms
    assert acetaminophen.source == "RxNorm local minimal fixture"


def test_vietnamese_aliases_record_provenance():
    terms = load_terminology(
        "icd10",
        RESOURCE_ROOT / "icd10_terms.tsv",
        aliases_path=RESOURCE_ROOT / "aliases.tsv",
    )
    headache = next(term for term in terms if term.code == "R51")

    assert headache.aliases[0].text == "đau đầu"
    assert headache.aliases[0].provenance == "manual_vi_bridge_us004_fixture"


def test_indexes_are_separate_and_lookup_local_aliases():
    indexes = build_default_terminology_indexes(RESOURCE_ROOT)

    icd_matches = indexes["icd10"].lookup("dau dau")
    rxnorm_matches = indexes["rxnorm"].lookup("paracetamol")

    assert indexes["icd10"].terminology == "icd10"
    assert indexes["rxnorm"].terminology == "rxnorm"
    assert icd_matches[0].code == "R51"
    assert rxnorm_matches[0].code == "161"


def test_official_task_example_candidates_are_local_resources():
    indexes = build_default_terminology_indexes(RESOURCE_ROOT)

    gerd_matches = indexes["icd10"].lookup("bệnh trào ngược dạ dày thực quản")
    chlorpheniramine = indexes["rxnorm"].lookup("Chlorpheniramine")
    capsaicin = indexes["rxnorm"].lookup("Capsaicin")

    assert [match.code for match in gerd_matches] == ["K21.0", "K21.9"]
    assert chlorpheniramine[0].code == "360047"
    assert capsaicin[0].code == "1660761"


def test_index_build_is_deterministic():
    terms = load_terminology(
        "icd10",
        RESOURCE_ROOT / "icd10_terms.tsv",
        aliases_path=RESOURCE_ROOT / "aliases.tsv",
    )

    first = build_terminology_index(tuple(reversed(terms)))
    second = build_terminology_index(terms)

    assert first.entries_by_normalized_text == second.entries_by_normalized_text
    assert list(first.entries_by_normalized_text) == sorted(first.entries_by_normalized_text)


def test_manifest_records_local_no_network_sources():
    indexes = build_default_terminology_indexes(RESOURCE_ROOT)

    manifest = indexes["icd10"].to_manifest()

    assert manifest["term_count"] == 5
    assert manifest["alias_count"] == 7
    assert manifest["network_required"] is False
    assert manifest["sources"] == [
        "ICD-10 local minimal fixture",
        "ICD-10 official task example fixture",
    ]
    assert "official_task_example_vi_bridge" in manifest["alias_provenance"]


def test_icd_bridge_aliases_have_more_coverage_than_rxnorm_aliases():
    indexes = build_default_terminology_indexes(RESOURCE_ROOT)

    assert indexes["icd10"].to_manifest()["alias_count"] > indexes["rxnorm"].to_manifest()["alias_count"]


def test_duplicate_codes_are_rejected(tmp_path):
    terms_path = tmp_path / "terms.tsv"
    terms_path.write_text(
        "code\tpreferred_name\tsynonyms\tsource\tversion\n"
        "A\tAlpha\t\tfixture\t1\n"
        "A\tAlpha duplicate\t\tfixture\t1\n",
        encoding="utf-8",
    )

    with pytest.raises(TerminologyError, match="duplicate code A"):
        load_terminology("icd10", terms_path)


def test_aliases_must_reference_loaded_codes(tmp_path):
    terms_path = tmp_path / "terms.tsv"
    aliases_path = tmp_path / "aliases.tsv"
    terms_path.write_text(
        "code\tpreferred_name\tsynonyms\tsource\tversion\n"
        "A\tAlpha\t\tfixture\t1\n",
        encoding="utf-8",
    )
    aliases_path.write_text(
        "terminology\tcode\talias\tprovenance\n"
        "icd10\tB\tbeta\tfixture_alias\n",
        encoding="utf-8",
    )

    with pytest.raises(TerminologyError, match="alias code"):
        load_terminology("icd10", terms_path, aliases_path=aliases_path)


def test_alias_rows_must_use_supported_terminology(tmp_path):
    terms_path = tmp_path / "terms.tsv"
    aliases_path = tmp_path / "aliases.tsv"
    terms_path.write_text(
        "code\tpreferred_name\tsynonyms\tsource\tversion\n"
        "A\tAlpha\t\tfixture\t1\n",
        encoding="utf-8",
    )
    aliases_path.write_text(
        "terminology\tcode\talias\tprovenance\n"
        "snomed\tA\talpha\tfixture_alias\n",
        encoding="utf-8",
    )

    with pytest.raises(TerminologyError, match="unsupported terminology"):
        load_terminology("icd10", terms_path, aliases_path=aliases_path)


def test_duplicate_alias_rows_are_rejected(tmp_path):
    terms_path = tmp_path / "terms.tsv"
    aliases_path = tmp_path / "aliases.tsv"
    terms_path.write_text(
        "code\tpreferred_name\tsynonyms\tsource\tversion\n"
        "A\tAlpha\t\tfixture\t1\n",
        encoding="utf-8",
    )
    aliases_path.write_text(
        "terminology\tcode\talias\tprovenance\n"
        "icd10\tA\talpha\tfixture_alias\n"
        "icd10\tA\talpha\tfixture_alias\n",
        encoding="utf-8",
    )

    with pytest.raises(TerminologyError, match="duplicate alias"):
        load_terminology("icd10", terms_path, aliases_path=aliases_path)


def test_normalization_folds_vietnamese_diacritics():
    assert normalize_term_text("Đái   tháo đường") == "dai thao duong"


def test_normalization_softens_hyphenated_medical_terms():
    assert (
        normalize_term_text("Bệnh trào ngược dạ dày - thực quản")
        == "benh trao nguoc da day thuc quan"
    )
