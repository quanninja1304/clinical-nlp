"""Build or verify the frozen private-like synthetic stress corpus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.evaluation.stress_dataset import (  # noqa: E402
    DEFAULT_STRESS_ROOT,
    StressDatasetError,
    build_stress_dataset,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Materialize deterministic synthetic stress notes, or verify the "
            "committed corpus byte-for-byte with --check."
        )
    )
    parser.add_argument(
        "--root",
        default=str(DEFAULT_STRESS_ROOT),
        help="Output root for notes, gold arrays, manifest, and distribution report.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write; fail if any canonical artifact is missing or changed.",
    )
    args = parser.parse_args(argv)

    try:
        report = build_stress_dataset(args.root, check=args.check)
    except (OSError, StressDatasetError) as error:
        print(
            json.dumps(
                {
                    "status": "error",
                    "check": args.check,
                    "root": str(args.root),
                    "error": f"{type(error).__name__}: {error}",
                },
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1

    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
