"""Evaluate the US-006 assertion predictor on seed/dev data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.assertions import RuleBasedAssertionPredictor, evaluate_assertions  # noqa: E402
from clinical_nlp.extraction import build_default_extractor  # noqa: E402
from clinical_nlp.extraction.metrics import load_gold_records  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate assertion diagnostics.")
    parser.add_argument("--root", default="data/training", help="Training data root.")
    parser.add_argument(
        "--terminology-root",
        default="data/terminology/minimal",
        help="Local terminology root.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.8,
        help="Minimum seed/dev assertion Jaccard for the rule baseline.",
    )
    args = parser.parse_args(argv)

    extractor = build_default_extractor(
        training_root=args.root,
        terminology_root=args.terminology_root,
    )
    predictor = RuleBasedAssertionPredictor()
    records = load_gold_records(args.root, splits=("seed", "dev"))
    predictions = {
        str(record["id"]): predictor.predict(
            str(record["text"]),
            extractor.extract(str(record["text"])),
        )
        for record in records
    }
    report = evaluate_assertions(records, predictions)

    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if report["assertions_score"] >= args.min_score else 1


if __name__ == "__main__":
    raise SystemExit(main())
