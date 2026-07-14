"""Fine-tune the local US-017 sequence-pair candidate reranker."""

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
    RerankerDependencyError,
    RerankerTrainingDataError,
    load_reranker_training_config,
    train_cross_encoder,
    validate_reranker_training_readiness,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a local multilingual cross-encoder on retrieved pairs."
    )
    parser.add_argument(
        "--config",
        default="data/training/configs/cross_encoder_training.json",
    )
    parser.add_argument("--base-model")
    parser.add_argument("--output-dir")
    parser.add_argument("--report-path")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-train-epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)

    try:
        config = load_reranker_training_config(args.config)
        updates = {}
        if args.base_model:
            updates["base_model"] = args.base_model
        if args.output_dir:
            updates["output_dir"] = args.output_dir
            if not args.report_path:
                updates["report_path"] = str(
                    Path(args.output_dir) / "training_report.json"
                )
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
        if updates:
            config = replace(config, **updates)

        report = (
            validate_reranker_training_readiness(config)
            if args.validate_only
            else train_cross_encoder(config)
        )
    except (
        DataValidationError,
        RerankerDependencyError,
        RerankerTrainingDataError,
        OSError,
        RuntimeError,
        ValueError,
    ) as error:
        payload = {
            "status": "error",
            "error": {
                "code": "us017_training_failed",
                "message": f"{type(error).__name__}: {error}",
            },
        }
        print(json.dumps(payload, ensure_ascii=True, sort_keys=True), file=sys.stderr)
        return 1

    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
