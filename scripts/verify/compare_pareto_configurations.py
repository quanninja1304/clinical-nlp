#!/usr/bin/env python3
"""Compare US-016 pipeline configurations and execute selected config A."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.tuning.pareto import (  # noqa: E402
    ParetoEvidenceError,
    build_pareto_report,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Synthesize executed US-013/014/015/017 evidence, keep US-018 "
            "diagnostic-only, and select the dev Pareto configuration."
        )
    )
    parser.add_argument(
        "--repo-root",
        default=str(PROJECT_ROOT),
        help="Repository root containing configs, data, and evidence.",
    )
    parser.add_argument(
        "--evidence-only",
        action="store_true",
        help="Skip the fresh rule/rule/alias dev execution (unit-test/debug only).",
    )
    args = parser.parse_args(argv)

    try:
        report = build_pareto_report(
            repo_root=args.repo_root,
            execute_actual=not args.evidence_only,
        )
    except ParetoEvidenceError as exc:
        report = {
            "schema_version": "clinical-nlp-us016-pareto-report-v1",
            "story": "US-016",
            "passed": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
