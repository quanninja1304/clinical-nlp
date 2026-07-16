"""Re-run an immutable US-012 source commit and compare the package exactly."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.reproducibility import (  # noqa: E402
    FreezeValidationError,
    reproduce_production_freeze,
    write_json_report,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce a US-012 run report from the same clean source commit."
    )
    parser.add_argument("--reference-report", required=True)
    parser.add_argument("--input-zip", default="input.zip")
    parser.add_argument("--report-path", help="Optional local reproduction-report path.")
    args = parser.parse_args(argv)

    try:
        reference = json.loads(
            Path(args.reference_report).read_text(encoding="utf-8-sig")
        )
        report = reproduce_production_freeze(
            reference,
            project_root=PROJECT_ROOT,
            input_zip=args.input_zip,
        )
        if args.report_path:
            write_json_report(args.report_path, report)
        print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    except (FreezeValidationError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"US-012 reproduction failed: {exc}", file=sys.stderr)
        return 1
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
