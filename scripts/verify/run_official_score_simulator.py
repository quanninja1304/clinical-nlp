"""Run the official score simulator against a local fixture directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.evaluation.official_scorer import score_documents  # noqa: E402
from clinical_nlp.validation.official_schema import ValidationError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run official score simulator over fixture/gold.json and pred.json."
    )
    parser.add_argument(
        "--fixture",
        required=True,
        help="Directory containing gold.json and pred.json document maps.",
    )
    args = parser.parse_args(argv)

    fixture_dir = Path(args.fixture)
    try:
        gold = _read_json(fixture_dir / "gold.json")
        predicted = _read_json(fixture_dir / "pred.json")
        result = score_documents(gold, predicted).to_dict()
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        print(f"Score simulator failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


def _read_json(path: Path):
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


if __name__ == "__main__":
    raise SystemExit(main())
