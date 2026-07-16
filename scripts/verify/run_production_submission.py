"""Execute the strict US-012 official production freeze."""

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
    run_production_freeze,
    write_json_report,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Configuration A on input.zip and enforce the US-012 freeze gates."
    )
    parser.add_argument("--input-zip", default="input.zip")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--zip-path", default="output.zip")
    parser.add_argument("--report-path", help="Optional local JSON run-report path.")
    parser.add_argument(
        "--production-config",
        default="configs/tuning/selected_thresholds.json",
    )
    parser.add_argument(
        "--runtime-config",
        default="configs/runtime_constraints.json",
    )
    parser.add_argument("--expected-source-commit")
    args = parser.parse_args(argv)

    expected_input_sha256 = _expected_input_sha256()
    try:
        report = run_production_freeze(
            project_root=PROJECT_ROOT,
            input_zip=args.input_zip,
            output_dir=args.output_dir,
            zip_path=args.zip_path,
            production_config=args.production_config,
            runtime_config=args.runtime_config,
            expected_input_sha256=expected_input_sha256,
            expected_source_commit=args.expected_source_commit,
        )
        if args.report_path:
            write_json_report(args.report_path, report)
        print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    except (FreezeValidationError, OSError, ValueError) as exc:
        print(f"US-012 production freeze failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _expected_input_sha256() -> str:
    path = PROJECT_ROOT / "data" / "training" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    return str(manifest["public_test_audit"]["source_zip_sha256"])


if __name__ == "__main__":
    raise SystemExit(main())
