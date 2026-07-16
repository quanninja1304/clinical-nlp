"""Check that official test inputs are not used for labels or tuning."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.data import check_test_set_leakage  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the official test leakage guard.")
    parser.add_argument(
        "--root",
        default="data/training",
        help="Training data root containing manifest.json.",
    )
    parser.add_argument(
        "--scope",
        choices=(
            "all",
            "data",
            "training",
            "tuning",
            "candidate_linking",
            "llm_adapter",
            "stress_eval",
        ),
        default="all",
        help="Subset of manifests/configs to inspect.",
    )
    args = parser.parse_args(argv)

    report = check_test_set_leakage(args.root, scope=args.scope)
    payload = {"scope": args.scope, **report.to_dict()}
    print(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
