"""Run the local Clinical NLP pipeline over an input directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.batch import run_batch_inference  # noqa: E402
from clinical_nlp.runtime import evaluate_runtime_constraints  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate output/*.json and output.zip.")
    parser.add_argument("--input-dir", default="test/input", help="Directory of input .txt files.")
    parser.add_argument("--output-dir", default="output", help="Directory for output JSON files.")
    parser.add_argument("--zip-path", default="output.zip", help="Path to write output.zip.")
    parser.add_argument(
        "--log-path",
        default="batch_inference_errors.jsonl",
        help="JSONL path for per-file fallback errors.",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        help="Require numbered files 1.txt through N.txt before running.",
    )
    parser.add_argument(
        "--no-package-validation",
        action="store_true",
        help="Skip validating the generated zip package.",
    )
    parser.add_argument(
        "--runtime-config",
        default="configs/runtime_constraints.json",
        help="Runtime constraint registry JSON checked before batch inference.",
    )
    parser.add_argument(
        "--skip-runtime-guard",
        action="store_true",
        help="Skip the runtime guard. Intended only for isolated debugging.",
    )
    args = parser.parse_args(argv)

    if not args.skip_runtime_guard:
        guard_report = evaluate_runtime_constraints(
            args.runtime_config,
            project_root=PROJECT_ROOT,
        )
        if not guard_report.passed:
            print(
                json.dumps(
                    guard_report.to_dict(),
                    ensure_ascii=True,
                    indent=2,
                    sort_keys=True,
                ),
                file=sys.stderr,
            )
            return 1

    report = run_batch_inference(
        args.input_dir,
        output_dir=args.output_dir,
        zip_path=args.zip_path,
        log_path=args.log_path,
        expected_count=args.expected_count,
        validate_package=not args.no_package_validation,
    )
    print(json.dumps(report.to_dict(), ensure_ascii=True, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
