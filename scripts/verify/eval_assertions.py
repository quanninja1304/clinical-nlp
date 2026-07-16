"""Evaluate rule, local-LLM, and confidence-gated assertion arms."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.assertions import (  # noqa: E402
    GATED_LLM_ASSERTION_METHOD,
    LLM_ASSERTION_METHOD,
    RULE_ASSERTION_METHOD,
    SUPPORTED_ASSERTION_METHODS,
    RuleBasedAssertionPredictor,
    build_assertion_predictor,
    evaluate_assertions,
)
from clinical_nlp.evaluation.official_scorer import score_documents  # noqa: E402
from clinical_nlp.extraction import build_default_extractor  # noqa: E402
from clinical_nlp.extraction.metrics import load_gold_records  # noqa: E402
from clinical_nlp.llm import (  # noqa: E402
    DEFAULT_SMALL_LLM_PATH,
    LLMGenerator,
    LocalTransformersLLM,
)


DEFAULT_SMALL_MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"


class AssertionEvaluationError(RuntimeError):
    """Raised for a controlled evaluation setup or execution failure."""


def evaluate_assertion_method(
    *,
    method: str,
    root: str | Path = "data/training",
    terminology_root: str | Path = "data/terminology/minimal",
    splits: Sequence[str] = ("seed", "dev"),
    model_path: str | Path = DEFAULT_SMALL_LLM_PATH,
    model_name: str = DEFAULT_SMALL_MODEL_NAME,
    device: str = "cuda",
    confidence_threshold: float = 0.8,
    max_input_tokens: int = 4096,
    max_new_tokens: int = 256,
    generator: LLMGenerator | None = None,
) -> dict[str, Any]:
    """Run one arm and return official plus assertion-specific diagnostics."""

    if method not in SUPPORTED_ASSERTION_METHODS:
        raise AssertionEvaluationError(f"unsupported assertion method: {method}")
    split_tuple = tuple(str(split) for split in splits)
    if not split_tuple:
        raise AssertionEvaluationError("at least one labeled split is required")

    records = load_gold_records(root, splits=split_tuple)
    extractor = build_default_extractor(
        training_root=root,
        terminology_root=terminology_root,
    )
    backend = generator
    if method != RULE_ASSERTION_METHOD and backend is None:
        backend = LocalTransformersLLM(
            model_path,
            model_name=model_name,
            device=device,
            max_input_tokens=max_input_tokens,
            max_new_tokens=max_new_tokens,
        )
    predictor = build_assertion_predictor(
        method,
        generator=backend,
        baseline=RuleBasedAssertionPredictor(),
        confidence_threshold=confidence_threshold,
        max_new_tokens=max_new_tokens,
        # Evaluation records the safe fallback output, but acceptance below
        # refuses to attribute an invalid response to the requested LLM arm.
        fallback_on_error=True,
    )

    predictions: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        record_id = str(record["id"])
        text = str(record["text"])
        predictions[record_id] = predictor.predict(text, extractor.extract(text))

    metrics = evaluate_assertions(records, predictions)
    official = score_documents(
        {
            str(record["id"]): list(record.get("entities", []))
            for record in records
        },
        predictions,
    ).to_dict()

    status_reporter = getattr(predictor, "status_report", None)
    if callable(status_reporter):
        adapter_report = status_reporter()
    else:
        eligible = int(metrics["eligible_items"])
        adapter_report = {
            "requested_method": RULE_ASSERTION_METHOD,
            "effective_method": RULE_ASSERTION_METHOD,
            "documents_seen": len(records),
            "eligible_entities": eligible,
            "gated_entities": 0,
            "llm_calls": 0,
            "valid_responses": 0,
            "invalid_responses": 0,
            "id_integrity_failures": 0,
            "fallback_invocation_rate": 0.0,
            "json_schema_validity_rate": 1.0,
            "batch_id_integrity_failure_rate": 0.0,
            "runtime": {
                "generated_tokens": 0,
                "average_generated_tokens": 0.0,
                "latency_p50_ms": 0.0,
                "latency_p95_ms": 0.0,
                "latency_total_ms": 0.0,
                "llm_documents_per_minute": 0.0,
                "gated_entities_per_second": 0.0,
                "peak_vram_bytes": 0,
            },
        }

    official_assertions = {
        "component": "assertions_score",
        "overall": {
            "assertions_score": official["assertions_score"],
            "items": official["items"],
        },
        "per_type": {
            entity_type: {
                "assertions_score": row["assertions_score"],
                "items": row["items"],
            }
            for entity_type, row in official["per_type"].items()
        },
    }
    fallback_rate = float(adapter_report["fallback_invocation_rate"])
    llm_calls = int(adapter_report["llm_calls"])
    invalid_responses = int(adapter_report["invalid_responses"])
    method_exercised = (
        method == RULE_ASSERTION_METHOD
        or (llm_calls > 0 and invalid_responses == 0)
    )

    backend_report: dict[str, Any] | None = None
    if backend is not None:
        backend_report = {
            "model_name": getattr(backend, "model_name", model_name),
            "model_path": str(model_path),
            "device": device,
            "local_files_only": True,
            "uses_external_api": False,
            "parameter_count": getattr(backend, "parameter_count", None),
        }

    return {
        "schema_version": "clinical-nlp-us014-assertion-eval-v1",
        "requested_method": method,
        "dataset": {
            "root": str(root),
            "splits": list(split_tuple),
            "documents": len(records),
            "official_test_usage": "forbidden",
        },
        "assertion_metrics": metrics,
        "official_score_simulator": official_assertions,
        "adapter": adapter_report,
        "model": backend_report,
        "gate_design": {
            "near_always_llm_threshold": 0.9,
            "near_always_llm": (
                method == GATED_LLM_ASSERTION_METHOD and fallback_rate >= 0.9
            ),
            "initial_threshold_owned_by_us014": confidence_threshold,
            "final_threshold_owner": "US-016",
        },
        "decision_context": {
            "production_default": RULE_ASSERTION_METHOD,
            "rule_baseline_preserved": True,
            "llm_invalid_response_action": "atomic_rule_baseline_fallback",
            "dev_set_is_small": True,
        },
        "acceptance": {
            "requested_method_exercised": method_exercised,
            "strict_json_and_id_integrity_passed": (
                method == RULE_ASSERTION_METHOD or invalid_responses == 0
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/training")
    parser.add_argument("--terminology-root", default="data/terminology/minimal")
    parser.add_argument(
        "--method",
        choices=SUPPORTED_ASSERTION_METHODS,
        default=RULE_ASSERTION_METHOD,
    )
    parser.add_argument(
        "--splits",
        default="seed,dev",
        help="Comma-separated labeled splits; official/public test is forbidden.",
    )
    parser.add_argument("--model-path", default=str(DEFAULT_SMALL_LLM_PATH))
    parser.add_argument("--model-name", default=DEFAULT_SMALL_MODEL_NAME)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--confidence-threshold", type=float, default=0.8)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Rule defaults to 0.8; LLM ablations default to reporting-only 0.0.",
    )
    args = parser.parse_args(argv)

    splits = tuple(part.strip() for part in args.splits.split(",") if part.strip())
    unsupported = sorted(set(splits) - {"seed", "dev", "silver"})
    if unsupported:
        parser.error(f"unsupported labeled splits: {unsupported}")
    if len(set(splits)) != len(splits) or not splits:
        parser.error("--splits must be a non-empty set without duplicates")
    if not 0.0 <= args.confidence_threshold <= 1.0:
        parser.error("--confidence-threshold must be within [0, 1]")
    if args.max_input_tokens < 1 or args.max_new_tokens < 1:
        parser.error("token limits must be positive")

    try:
        report = evaluate_assertion_method(
            method=args.method,
            root=args.root,
            terminology_root=args.terminology_root,
            splits=splits,
            model_path=args.model_path,
            model_name=args.model_name,
            device=args.device,
            confidence_threshold=args.confidence_threshold,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
        )
    except Exception as exc:  # noqa: BLE001 - controlled verification error JSON.
        error = {
            "requested_method": args.method,
            "status": "error",
            "error": {
                "code": "assertion_evaluation_failed",
                "message": f"{type(exc).__name__}: {exc}",
            },
        }
        print(json.dumps(error, ensure_ascii=True, sort_keys=True), file=sys.stderr)
        return 2

    minimum = args.min_score
    if minimum is None:
        minimum = 0.8 if args.method == RULE_ASSERTION_METHOD else 0.0
    score = float(report["official_score_simulator"]["overall"]["assertions_score"])
    passed = (
        bool(report["acceptance"]["requested_method_exercised"])
        and bool(report["acceptance"]["strict_json_and_id_integrity_passed"])
        and score >= minimum
    )
    report["acceptance"].update(
        {
            "minimum_assertions_score": minimum,
            "passed": passed,
        }
    )
    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
