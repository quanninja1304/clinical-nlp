"""Validate local training/dev/silver/audit data artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.data import DataValidationError, validate_training_data  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate US-003 training data.")
    parser.add_argument(
        "--root",
        default="data/training",
        help="Training data root containing manifest.json.",
    )
    args = parser.parse_args(argv)

    try:
        report = validate_training_data(args.root)
    except DataValidationError as exc:
        print("Training data validation failed:", file=sys.stderr)
        for issue in exc.issues:
            print(f"- {issue}", file=sys.stderr)
        return 1

    print(json.dumps(report.to_dict(), ensure_ascii=True, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
