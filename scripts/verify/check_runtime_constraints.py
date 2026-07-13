"""Check local-only runtime constraints for reproducible inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.runtime import evaluate_runtime_constraints  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate runtime constraints.")
    parser.add_argument(
        "--config",
        default="configs/runtime_constraints.json",
        help="Runtime constraint registry JSON.",
    )
    args = parser.parse_args(argv)

    report = evaluate_runtime_constraints(args.config, project_root=PROJECT_ROOT)
    print(json.dumps(report.to_dict(), ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
