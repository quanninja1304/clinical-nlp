"""Validate committed US-012 freeze evidence and optional local package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.reproducibility import (  # noqa: E402
    DEFAULT_EVIDENCE_PATH,
    FreezeValidationError,
    validate_freeze_evidence,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the US-012 freeze manifest.")
    parser.add_argument("--evidence", default=str(DEFAULT_EVIDENCE_PATH))
    parser.add_argument(
        "--evidence-only",
        action="store_true",
        help="Validate tracked evidence without requiring ignored local artifacts.",
    )
    parser.add_argument("--package", default="output.zip")
    parser.add_argument("--input-zip", default="input.zip")
    args = parser.parse_args(argv)

    try:
        report = validate_freeze_evidence(
            args.evidence,
            project_root=PROJECT_ROOT,
            package_path=None if args.evidence_only else args.package,
            input_zip=None if args.evidence_only else args.input_zip,
        )
        print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    except (FreezeValidationError, OSError, ValueError) as exc:
        print(f"US-012 verification failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
