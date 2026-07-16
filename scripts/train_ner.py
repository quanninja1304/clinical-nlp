"""Fine-tune the self-hosted US-013 neural NER model on seed and silver data."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.data import DataValidationError  # noqa: E402
from clinical_nlp.training import (  # noqa: E402
    NerDependencyError,
    NerTrainingDataError,
    load_ner_training_config,
    train_ner,
    validate_ner_training_readiness,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune a local Transformers token classifier for the five official "
            "clinical entity types."
        )
    )
    parser.add_argument(
        "--config",
        default="data/training/configs/ner_training.json",
        help="NER training configuration JSON.",
    )
    parser.add_argument("--base-model", help="Override the configured base model/path.")
    parser.add_argument("--output-dir", help="Override the checkpoint output directory.")
    parser.add_argument("--report-path", help="Override the training report path.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-train-epochs", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable CUDA mixed-precision training.",
    )
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Forbid/allow resolving the base model from the Hugging Face Hub.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Check split coverage and leakage without loading torch/model weights.",
    )
    args = parser.parse_args(argv)

    try:
        config = load_ner_training_config(args.config)
        updates = {}
        if args.base_model:
            updates["base_model"] = args.base_model
        if args.output_dir:
            updates["output_dir"] = args.output_dir
            if not args.report_path:
                updates["report_path"] = str(Path(args.output_dir) / "training_report.json")
        if args.report_path:
            updates["report_path"] = args.report_path
        if args.device:
            updates["device"] = args.device
        if args.seed is not None:
            if args.seed < 0:
                parser.error("--seed must be non-negative")
            updates["seed"] = args.seed
        if args.num_train_epochs is not None:
            if args.num_train_epochs <= 0:
                parser.error("--num-train-epochs must be positive")
            updates["num_train_epochs"] = args.num_train_epochs
        if args.learning_rate is not None:
            if args.learning_rate <= 0:
                parser.error("--learning-rate must be positive")
            updates["learning_rate"] = args.learning_rate
        if args.fp16 is not None:
            updates["fp16"] = args.fp16
        if args.local_files_only is not None:
            updates["local_files_only"] = args.local_files_only
        if updates:
            config = replace(config, **updates)

        report = (
            validate_ner_training_readiness(config)
            if args.validate_only
            else train_ner(config)
        )
    except (DataValidationError, NerDependencyError, NerTrainingDataError, OSError) as exc:
        print(f"NER training failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
