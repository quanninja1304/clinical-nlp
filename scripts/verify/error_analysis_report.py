"""Generate the US-010 dev-set error analysis and threshold tuning report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.tuning import build_error_analysis_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build error analysis report.")
    parser.add_argument("--root", default="data/training", help="Training data root.")
    parser.add_argument(
        "--terminology-root",
        default="data/terminology/minimal",
        help="Local terminology root.",
    )
    parser.add_argument("--split", default="dev", help="Internal split to tune on.")
    parser.add_argument(
        "--pipeline",
        choices=("baseline", "final"),
        default="baseline",
        help="Execute the historical baseline report or the selected US-016 config.",
    )
    args = parser.parse_args(argv)

    report = build_error_analysis_report(
        root=args.root,
        terminology_root=args.terminology_root,
        split=args.split,
        pipeline=args.pipeline,
    )
    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    if not report.get("passed"):
        return 1
    before = report["score_before"]["final_score"]
    after = report["score_after"]["final_score"]
    return 0 if after >= before else 1


if __name__ == "__main__":
    raise SystemExit(main())
