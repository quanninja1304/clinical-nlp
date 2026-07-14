"""Run the local Clinical NLP pipeline over an input directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.batch import build_default_pipeline, run_batch_inference  # noqa: E402
from clinical_nlp.assertions import SUPPORTED_ASSERTION_METHODS  # noqa: E402
from clinical_nlp.linking import (  # noqa: E402
    DEFAULT_CROSS_ENCODER_MODEL_PATH,
    SUPPORTED_CANDIDATE_METHODS,
)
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
        "--model",
        choices=("rule", "neural", "rule_neural_hybrid"),
        default="rule",
        help="US-013 extraction arm. Neural loading is local-only.",
    )
    parser.add_argument(
        "--model-path",
        default="models/us013-neural-ner/checkpoint-final",
        help="Local neural checkpoint used by neural/hybrid modes.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Neural inference device.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.0,
        help="Minimum mean token probability for a decoded neural span.",
    )
    parser.add_argument(
        "--assertion-method",
        choices=SUPPORTED_ASSERTION_METHODS,
        default="rule",
        help=(
            "Assertion arm. Rule remains the production default; llm and "
            "gated_llm load a local-only US-014 checkpoint lazily."
        ),
    )
    parser.add_argument(
        "--llm-model-path",
        default="models/us014-self-hosted-llm/qwen3-4b-instruct-2507",
        help="Local-only causal-LM checkpoint used by US-014 assertion modes.",
    )
    parser.add_argument(
        "--llm-model-name",
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="Provenance name reported for the local US-014 checkpoint.",
    )
    parser.add_argument(
        "--llm-device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Device for the optional local US-014 generator.",
    )
    parser.add_argument(
        "--assertion-confidence-threshold",
        type=float,
        default=0.8,
        help="Initial heuristic gate; LLM is called below this confidence.",
    )
    parser.add_argument(
        "--llm-max-input-tokens",
        type=int,
        default=4096,
        help="Reject and rule-fallback instead of truncating longer prompts.",
    )
    parser.add_argument(
        "--llm-max-new-tokens",
        type=int,
        default=256,
        help="Maximum compact JSON tokens for one document call.",
    )
    parser.add_argument(
        "--candidate-method",
        choices=SUPPORTED_CANDIDATE_METHODS,
        default="alias",
        help=(
            "Candidate linking/reranking arm. Alias remains the production "
            "default; cross_encoder is an optional local US-017 mode."
        ),
    )
    parser.add_argument(
        "--embedding-model-path",
        default="models/us015-multilingual-embedding/model",
        help="Local-only multilingual embedding model directory.",
    )
    parser.add_argument(
        "--embedding-index-root",
        default="models/us015-multilingual-embedding/indexes",
        help="Directory containing separate icd10.npz and rxnorm.npz indexes.",
    )
    parser.add_argument(
        "--embedding-device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for candidate-query encoding; index lookup itself is CPU-local.",
    )
    parser.add_argument(
        "--cross-encoder-model-path",
        default=str(DEFAULT_CROSS_ENCODER_MODEL_PATH),
        help="Local-only US-017 sequence-pair checkpoint directory.",
    )
    parser.add_argument(
        "--cross-encoder-device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for optional US-017 cross-encoder scoring.",
    )
    parser.add_argument(
        "--cross-encoder-batch-size",
        type=int,
        default=32,
        help="Pair-scoring batch size for the optional cross-encoder.",
    )
    parser.add_argument(
        "--cross-encoder-max-length",
        type=int,
        default=256,
        help="Maximum sequence-pair token length for the cross-encoder.",
    )
    parser.add_argument(
        "--skip-runtime-guard",
        action="store_true",
        help="Skip the runtime guard. Intended only for isolated debugging.",
    )
    args = parser.parse_args(argv)

    if args.cross_encoder_batch_size < 1:
        parser.error("--cross-encoder-batch-size must be at least 1")
    if args.cross_encoder_max_length < 1:
        parser.error("--cross-encoder-max-length must be at least 1")
    if not 0.0 <= args.assertion_confidence_threshold <= 1.0:
        parser.error("--assertion-confidence-threshold must be within [0, 1]")
    if args.llm_max_input_tokens < 1:
        parser.error("--llm-max-input-tokens must be at least 1")
    if args.llm_max_new_tokens < 1:
        parser.error("--llm-max-new-tokens must be at least 1")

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

    pipeline = build_default_pipeline(
        extraction_model=args.model,
        model_path=args.model_path,
        device=None if args.device == "auto" else args.device,
        confidence_threshold=args.confidence_threshold,
        assertion_method=args.assertion_method,
        llm_model_path=args.llm_model_path,
        llm_model_name=args.llm_model_name,
        llm_device=args.llm_device,
        assertion_confidence_threshold=args.assertion_confidence_threshold,
        llm_max_input_tokens=args.llm_max_input_tokens,
        llm_max_new_tokens=args.llm_max_new_tokens,
        candidate_method=args.candidate_method,
        embedding_model_path=args.embedding_model_path,
        embedding_index_dir=args.embedding_index_root,
        embedding_device=args.embedding_device,
        cross_encoder_model_path=args.cross_encoder_model_path,
        cross_encoder_device=args.cross_encoder_device,
        cross_encoder_batch_size=args.cross_encoder_batch_size,
        cross_encoder_max_length=args.cross_encoder_max_length,
    )
    report = run_batch_inference(
        args.input_dir,
        output_dir=args.output_dir,
        zip_path=args.zip_path,
        log_path=args.log_path,
        expected_count=args.expected_count,
        validate_package=not args.no_package_validation,
        pipeline=pipeline,
    )
    payload = report.to_dict()
    print(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
