"""Validate a Round 1 ``output.zip`` submission package."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.validation.official_schema import (  # noqa: E402
    ValidationError,
    validate_submission_package,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate output.zip/output/*.json submission structure."
    )
    parser.add_argument(
        "zip_path",
        nargs="?",
        default="output.zip",
        help="Path to output.zip. Defaults to ./output.zip.",
    )
    parser.add_argument(
        "--input-dir",
        help="Optional directory containing source .txt files for offset checks.",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        help="Require exactly output/1.json through output/N.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate a generated smoke package instead of reading output.zip.",
    )
    args = parser.parse_args(argv)

    try:
        if args.dry_run:
            _run_dry_run()
            print("Submission package dry-run validation passed.")
        else:
            validate_submission_package(
                args.zip_path,
                input_dir=args.input_dir,
                expected_count=args.expected_count,
            )
            print(f"Submission package validation passed: {args.zip_path}")
    except ValidationError as exc:
        print("Submission package validation failed:", file=sys.stderr)
        for issue in exc.issues:
            print(f"- {issue}", file=sys.stderr)
        return 1

    return 0


def _run_dry_run() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        input_dir = root / "input"
        input_dir.mkdir()

        raw_text = "Bệnh nhân đau đầu, không sốt."
        input_path = input_dir / "1.txt"
        input_path.write_text(raw_text, encoding="utf-8")

        entity_text = "đau đầu"
        start = raw_text.index(entity_text)
        payload = [
            {
                "text": entity_text,
                "position": [start, start + len(entity_text)],
                "type": "TRIỆU_CHỨNG",
                "assertions": [],
                "candidates": [],
            }
        ]

        zip_path = root / "output.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(
                "output/1.json",
                json.dumps(payload, ensure_ascii=False),
            )

        validate_submission_package(zip_path, input_dir=input_dir)


if __name__ == "__main__":
    raise SystemExit(main())
