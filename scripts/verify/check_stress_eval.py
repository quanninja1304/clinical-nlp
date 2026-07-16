"""Validate the frozen private-like stress corpus and its provenance contract."""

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
        description="Check exact bytes, schema, offsets, coverage, and provenance."
    )
    parser.add_argument("--root", default=str(DEFAULT_STRESS_ROOT))
    args = parser.parse_args(argv)

    try:
        report = build_stress_dataset(args.root, check=True)
    except StressDatasetError as exc:
        print(
            json.dumps(
                {
                    "schema_version": "clinical-nlp-stress-check-v1",
                    "status": "failed",
                    "acceptance": {"passed": False},
                    "error": f"{type(exc).__name__}: {exc}",
                },
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            )
        )
        return 1

    payload = {
        "schema_version": "clinical-nlp-stress-check-v1",
        "status": "passed",
        "dataset": report,
        "acceptance": {
            "passed": True,
            "frozen_bytes_match_builder": True,
            "raw_offsets_validated": report["raw_offsets_validated"],
            "all_official_entity_types_covered": report[
                "all_official_entity_types_covered"
            ],
            "public_content_copied": report["public_content_copied"],
            "input_zip_per_file_content_used": report[
                "input_zip_per_file_content_used"
            ],
        },
    }
    print(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
