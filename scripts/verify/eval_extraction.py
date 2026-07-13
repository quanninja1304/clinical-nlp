"""Evaluate the US-005 entity extraction/type baseline on seed/dev data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.extraction import (  # noqa: E402
    build_default_extractor,
    evaluate_exact_component,
    evaluate_extraction,
    extract_lab_prepass_entities,
)
from clinical_nlp.extraction.metrics import load_gold_records  # noqa: E402
from clinical_nlp.validation.official_schema import OFFICIAL_ENTITY_TYPES  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate entity extraction diagnostics.")
    parser.add_argument("--root", default="data/training", help="Training data root.")
    parser.add_argument(
        "--terminology-root",
        default="data/terminology/minimal",
        help="Local terminology root.",
    )
    parser.add_argument(
        "--min-macro-f1",
        type=float,
        default=0.4,
        help="Schedule safety floor for seed/dev macro F1.",
    )
    args = parser.parse_args(argv)

    extractor = build_default_extractor(
        training_root=args.root,
        terminology_root=args.terminology_root,
    )
    records = load_gold_records(args.root, splits=("seed", "dev"))
    predictions = {str(record["id"]): extractor.extract(str(record["text"])) for record in records}
    report = evaluate_extraction(records, predictions)
    lab_prepass_predictions = {
        str(record["id"]): extract_lab_prepass_entities(str(record["text"]))
        for record in records
    }
    report["lab_prepass"] = evaluate_exact_component(
        records,
        lab_prepass_predictions,
        entity_types=(OFFICIAL_ENTITY_TYPES[1], OFFICIAL_ENTITY_TYPES[2]),
    )

    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if report["macro_f1"] >= args.min_macro_f1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
