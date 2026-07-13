"""Verify local ICD-10 and RxNorm terminology index builds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.terminology import (  # noqa: E402
    TerminologyError,
    build_default_terminology_indexes,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and sanity-check local ICD-10/RxNorm indexes."
    )
    parser.add_argument(
        "--root",
        default="data/terminology/minimal",
        help="Directory containing icd10_terms.tsv, rxnorm_terms.tsv, and aliases.tsv.",
    )
    args = parser.parse_args(argv)

    try:
        indexes = build_default_terminology_indexes(args.root)
        _assert_index(indexes["icd10"], ("đau đầu", "bệnh trào ngược dạ dày thực quản"))
        _assert_index(indexes["rxnorm"], ("paracetamol", "chlorpheniramine", "capsaicin"))
    except TerminologyError as exc:
        print(f"Terminology index validation failed: {exc}", file=sys.stderr)
        return 1

    summary = {
        name: {
            **index.to_manifest(),
            "sample_lookup": [
                _lookup_row(match)
                for query in (
                    ("đau đầu", "bệnh trào ngược dạ dày thực quản")
                    if name == "icd10"
                    else ("paracetamol", "chlorpheniramine", "capsaicin")
                )
                for match in index.lookup(query)
            ],
        }
        for name, index in indexes.items()
    }
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


def _assert_index(index, sample_queries: tuple[str, ...]) -> None:
    if index.term_count == 0:
        raise TerminologyError(f"{index.terminology}: no terms loaded")
    if index.entry_count < index.term_count:
        raise TerminologyError(f"{index.terminology}: index has fewer entries than terms")
    if index.to_manifest()["network_required"] is not False:
        raise TerminologyError(f"{index.terminology}: index must not require network")
    for sample_query in sample_queries:
        if not index.lookup(sample_query):
            raise TerminologyError(f"{index.terminology}: sample lookup failed for {sample_query}")


def _lookup_row(match) -> dict[str, str]:
    return {
        "code": match.code,
        "text": match.text,
        "kind": match.kind,
        "provenance": match.provenance,
    }


if __name__ == "__main__":
    raise SystemExit(main())
