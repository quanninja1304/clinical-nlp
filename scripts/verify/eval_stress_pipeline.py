#!/usr/bin/env python3
"""Run every available pipeline variant on the frozen private-like stress set."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.evaluation.stress_pipeline import (  # noqa: E402
    evaluate_all_stress_variants,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate all implemented extraction, assertion, retrieval, and "
            "reranking variants on the frozen private-like stress corpus."
        )
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run the complete frozen benchmark matrix (required).",
    )
    parser.add_argument(
        "--stress-root",
        default="data/stress/private_like",
        help="Frozen stress corpus root.",
    )
    parser.add_argument("--training-root", default="data/training")
    parser.add_argument(
        "--terminology-root", default="data/terminology/minimal"
    )
    parser.add_argument(
        "--ner-model-path",
        default="models/us013-neural-ner/checkpoint-final",
    )
    parser.add_argument(
        "--embedding-model-path",
        default="models/us015-multilingual-embedding/model",
    )
    parser.add_argument(
        "--embedding-index-root",
        default="models/us015-multilingual-embedding/indexes",
    )
    parser.add_argument(
        "--cross-encoder-model-path",
        default="models/us017-cross-encoder/checkpoint-final",
    )
    parser.add_argument(
        "--llm-model-path",
        default="models/us014-self-hosted-llm/qwen3-4b-instruct-2507",
    )
    parser.add_argument(
        "--llm-model-name", default="Qwen/Qwen3-4B-Instruct-2507"
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Device used by local neural models.",
    )
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--sample-interval-ms", type=int, default=1000)
    parser.add_argument(
        "--report",
        help=(
            "Optional JSON report path. The same complete report is always "
            "written to stdout."
        ),
    )
    parser.add_argument(
        "--require-all-arms",
        action="store_true",
        help=(
            "Also return nonzero when optional arms are skipped or complete "
            "with invalid outputs. Failed reports always return nonzero."
        ),
    )
    args = parser.parse_args(argv)

    if not args.all:
        parser.error("--all is required; partial matrices are intentionally unsupported")
    if args.gpu_index < 0:
        parser.error("--gpu-index must be non-negative")
    if args.sample_interval_ms < 25:
        parser.error("--sample-interval-ms must be at least 25")

    # Normal evaluation is strictly local. These settings also guard against a
    # future dependency accidentally attempting a background hub lookup.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    try:
        report = evaluate_all_stress_variants(
            stress_root=args.stress_root,
            training_root=args.training_root,
            terminology_root=args.terminology_root,
            ner_model_path=args.ner_model_path,
            embedding_model_path=args.embedding_model_path,
            embedding_index_root=args.embedding_index_root,
            cross_encoder_model_path=args.cross_encoder_model_path,
            llm_model_path=args.llm_model_path,
            llm_model_name=args.llm_model_name,
            device=args.device,
            gpu_index=args.gpu_index,
            sample_interval_ms=args.sample_interval_ms,
        )
    except Exception as exc:  # Keep orchestration failures machine-readable.
        failure: dict[str, Any] = {
            "schema_version": "clinical-nlp-private-like-pipeline-eval-v1",
            "status": "failed",
            "error": {
                "code": "stress_evaluation_orchestration_failed",
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }
        print(json.dumps(failure, ensure_ascii=False, indent=2, sort_keys=True))
        return 2

    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)

    report_status = report.get("status")
    if report_status == "failed":
        return 1
    if args.require_all_arms and report_status != "completed":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
