"""Benchmark US-013 rule, neural, and rule-neural-hybrid arms on one dev set."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.extraction import (  # noqa: E402
    HybridEntityExtractor,
    build_default_extractor,
    build_neural_extractor,
)
from clinical_nlp.extraction.evaluation import evaluate_extractor  # noqa: E402
from clinical_nlp.extraction.metrics import load_gold_records  # noqa: E402


DEFAULT_MODEL_PATH = "models/us013-neural-ner/checkpoint-final"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the three-arm US-013 NER ablation.")
    parser.add_argument("--root", default="data/training")
    parser.add_argument("--terminology-root", default="data/terminology/minimal")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--split", default="dev", choices=("dev",))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--confidence-threshold", type=float, default=0.0)
    parser.add_argument("--report", help="Optional path for durable JSON evidence.")
    args = parser.parse_args(argv)

    records = load_gold_records(args.root, splits=(args.split,))
    rule = build_default_extractor(
        training_root=args.root,
        terminology_root=args.terminology_root,
    )
    neural = build_neural_extractor(
        args.model_path,
        device=None if args.device == "auto" else args.device,
        max_length=args.max_length,
        stride=args.stride,
        batch_size=args.batch_size,
        confidence_threshold=args.confidence_threshold,
    )
    hybrid = HybridEntityExtractor(
        neural_extractor=neural,
        rule_extractor=rule,
        fallback_on_neural_error=False,
    )

    reports = {
        "rule": evaluate_extractor(rule, records, model_name="rule", split=args.split),
        "neural": evaluate_extractor(
            neural,
            records,
            model_name="neural",
            split=args.split,
        ),
        "rule_neural_hybrid": evaluate_extractor(
            hybrid,
            records,
            model_name="rule_neural_hybrid",
            split=args.split,
        ),
    }
    _assert_same_records(reports)

    selected = _select_mode(reports)
    rule_text_score = float(reports["rule"]["text_score"])
    neural_text_score = float(reports["neural"]["text_score"])
    report: dict[str, Any] = {
        "story": "US-013",
        "split": args.split,
        "same_dev_set": True,
        "official_metric_used": "text_score",
        "runtime": _runtime_evidence(neural),
        "training": _read_training_report(Path(args.model_path)),
        "modes": reports,
        "decision": {
            "selected_mode": selected,
            "neural_underperforms_rule": neural_text_score < rule_text_score,
            "rule_text_score": rule_text_score,
            "neural_text_score": neural_text_score,
            "policy": (
                "maximize official simulator text_score, then macro_f1; keep the "
                "rule baseline on exact ties to avoid an unnecessary weight dependency"
            ),
            "justification": _decision_justification(selected, reports),
        },
    }

    rendered = json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


def _select_mode(reports: dict[str, dict[str, Any]]) -> str:
    tie_preference = {"rule": 2, "rule_neural_hybrid": 1, "neural": 0}
    return max(
        reports,
        key=lambda mode: (
            float(reports[mode]["text_score"]),
            float(reports[mode]["diagnostics"]["macro_f1"]),
            tie_preference[mode],
        ),
    )


def _decision_justification(selected: str, reports: dict[str, dict[str, Any]]) -> str:
    scores = {mode: float(report["text_score"]) for mode, report in reports.items()}
    return (
        f"Selected {selected}: dev text_score values were "
        f"rule={scores['rule']:.6f}, neural={scores['neural']:.6f}, "
        f"rule_neural_hybrid={scores['rule_neural_hybrid']:.6f}."
    )


def _assert_same_records(reports: dict[str, dict[str, Any]]) -> None:
    record_sets = {tuple(report["record_ids"]) for report in reports.values()}
    if len(record_sets) != 1:
        raise RuntimeError("ablation arms did not evaluate the same ordered record ids")


def _runtime_evidence(neural: Any) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        import torch

        evidence.update(
            {
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "gpu_memory_bytes": (
                    torch.cuda.get_device_properties(0).total_memory
                    if torch.cuda.is_available()
                    else None
                ),
            }
        )
    except ImportError:
        evidence["cuda_available"] = False

    model = getattr(neural, "model", None)
    if model is not None and hasattr(model, "parameters"):
        evidence["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
    return evidence


def _read_training_report(model_path: Path) -> dict[str, Any]:
    for name in ("training_report.json", "train_report.json"):
        path = model_path / name
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8-sig") as handle:
            report = json.load(handle)
        if isinstance(report, dict):
            return report
    return {"report_found": False, "model_path": str(model_path)}


if __name__ == "__main__":
    raise SystemExit(main())
