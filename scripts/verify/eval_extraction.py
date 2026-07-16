"""Evaluate rule, neural, or rule-neural-hybrid extraction on one gold split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.extraction import (  # noqa: E402
    build_default_extractor,
    build_hybrid_extractor,
    build_neural_extractor,
    evaluate_exact_component,
    extract_lab_prepass_entities,
)
from clinical_nlp.extraction.evaluation import evaluate_extractor  # noqa: E402
from clinical_nlp.extraction.metrics import load_gold_records  # noqa: E402
from clinical_nlp.validation.official_schema import OFFICIAL_ENTITY_TYPES  # noqa: E402


MODEL_CHOICES = ("rule", "neural", "rule_neural_hybrid")
DEFAULT_MODEL_PATH = "models/us013-neural-ner/checkpoint-final"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate US-005/US-013 extraction diagnostics and text_score."
    )
    parser.add_argument("--root", default="data/training", help="Training data root.")
    parser.add_argument(
        "--terminology-root",
        default="data/terminology/minimal",
        help="Local terminology root.",
    )
    parser.add_argument("--model", choices=MODEL_CHOICES, default="rule")
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="Local neural checkpoint directory; network loading is disabled.",
    )
    parser.add_argument(
        "--split",
        choices=("seed", "dev", "silver"),
        default="dev",
        help="Evaluate one fixed split. US-013 ablations use dev.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Neural inference device.",
    )
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--confidence-threshold", type=float, default=0.0)
    parser.add_argument(
        "--min-macro-f1",
        type=float,
        help=(
            "Optional quality floor. The legacy rule default is 0.4; neural "
            "ablations report underperformance without forcing adoption."
        ),
    )
    parser.add_argument("--report", help="Optional path for the JSON report.")
    args = parser.parse_args(argv)

    extractor = _build_extractor(args)
    records = load_gold_records(args.root, splits=(args.split,))
    report = evaluate_extractor(
        extractor,
        records,
        model_name=args.model,
        split=args.split,
    )
    lab_prepass_predictions = {
        str(record["id"]): extract_lab_prepass_entities(str(record["text"]))
        for record in records
    }
    report["lab_prepass"] = evaluate_exact_component(
        records,
        lab_prepass_predictions,
        entity_types=(OFFICIAL_ENTITY_TYPES[1], OFFICIAL_ENTITY_TYPES[2]),
    )

    floor = args.min_macro_f1
    if floor is None:
        floor = 0.4 if args.model == "rule" else 0.0
    macro_f1 = float(report["diagnostics"]["macro_f1"])
    report["quality_gate"] = {
        "metric": "macro_f1",
        "threshold": floor,
        "passed": macro_f1 >= floor,
    }

    rendered = json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["quality_gate"]["passed"] else 1


def _build_extractor(args: argparse.Namespace) -> Any:
    if args.model == "rule":
        return build_default_extractor(
            training_root=args.root,
            terminology_root=args.terminology_root,
        )

    device = None if args.device == "auto" else args.device
    shared = {
        "model_path": args.model_path,
        "device": device,
        "max_length": args.max_length,
        "stride": args.stride,
        "batch_size": args.batch_size,
        "confidence_threshold": args.confidence_threshold,
    }
    if args.model == "neural":
        return build_neural_extractor(**shared)
    return build_hybrid_extractor(
        **shared,
        training_root=args.root,
        terminology_root=args.terminology_root,
        # An ablation must fail if neural inference fails; otherwise this arm
        # would silently become the rule-only baseline.
        fallback_on_neural_error=False,
    )


if __name__ == "__main__":
    raise SystemExit(main())
