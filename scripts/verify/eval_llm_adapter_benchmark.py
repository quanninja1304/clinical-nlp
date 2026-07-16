"""Benchmark US-014 assertion arms with the small and quality-ceiling LLMs."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.assertions import (  # noqa: E402
    GATED_LLM_ASSERTION_METHOD,
    LLM_ASSERTION_METHOD,
    RULE_ASSERTION_METHOD,
)
from clinical_nlp.llm import (  # noqa: E402
    DEFAULT_CEILING_LLM_PATH,
    DEFAULT_SMALL_LLM_PATH,
    LocalTransformersLLM,
)
from scripts.verify.eval_assertions import evaluate_assertion_method  # noqa: E402


MODEL_CONFIGS = (
    {
        "role": "small",
        "model_name": "Qwen/Qwen3-4B-Instruct-2507",
        "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "license": "Apache-2.0",
        "parameter_count": 4022468096,
        "non_thinking_mode": "native_non_thinking_only",
    },
    {
        "role": "quality_ceiling",
        "model_name": "Qwen/Qwen3-8B",
        "revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "license": "Apache-2.0",
        "parameter_count": 8190735360,
        "non_thinking_mode": "chat_template_enable_thinking_false",
    },
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/training")
    parser.add_argument("--terminology-root", default="data/terminology/minimal")
    parser.add_argument(
        "--splits",
        default="dev",
        help="Internal labeled splits only; defaults to the US-014 dev benchmark.",
    )
    parser.add_argument("--small-model-path", default=str(DEFAULT_SMALL_LLM_PATH))
    parser.add_argument(
        "--ceiling-model-path", default=str(DEFAULT_CEILING_LLM_PATH)
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--confidence-threshold", type=float, default=0.8)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--skip-ceiling",
        action="store_true",
        help="Record the ceiling as explicitly deferred after running the small model.",
    )
    args = parser.parse_args(argv)

    splits = tuple(part.strip() for part in args.splits.split(",") if part.strip())
    if not splits or len(splits) != len(set(splits)):
        parser.error("--splits must be non-empty and contain no duplicates")
    unsupported = sorted(set(splits) - {"seed", "dev", "silver"})
    if unsupported:
        parser.error(f"unsupported labeled splits: {unsupported}")
    if not 0.0 <= args.confidence_threshold <= 1.0:
        parser.error("--confidence-threshold must be within [0, 1]")
    if args.max_input_tokens < 1 or args.max_new_tokens < 1:
        parser.error("token limits must be positive")

    try:
        rule = evaluate_assertion_method(
            method=RULE_ASSERTION_METHOD,
            root=args.root,
            terminology_root=args.terminology_root,
            splits=splits,
        )
        model_runs = _run_model_benchmarks(args, splits)
    except Exception as exc:  # noqa: BLE001 - structured setup/runtime failure.
        payload = {
            "schema_version": "clinical-nlp-us014-llm-benchmark-v1",
            "status": "error",
            "error": {
                "code": "llm_adapter_benchmark_failed",
                "message": f"{type(exc).__name__}: {exc}",
            },
        }
        print(json.dumps(payload, ensure_ascii=True, sort_keys=True), file=sys.stderr)
        return 2

    table = [_assertion_table_row("rule", "rule", rule)]
    for model_run in model_runs:
        for method, report in model_run.get("assertion_arms", {}).items():
            table.append(
                _assertion_table_row(
                    model_run["role"],
                    method,
                    report,
                )
            )

    small = next((row for row in model_runs if row["role"] == "small"), None)
    ceiling = next(
        (row for row in model_runs if row["role"] == "quality_ceiling"),
        None,
    )
    small_completed = bool(small and small.get("status") == "completed")
    small_valid = bool(
        small_completed
        and all(
            arm["acceptance"]["strict_json_and_id_integrity_passed"]
            for arm in small["assertion_arms"].values()
        )
    )
    ceiling_status = ceiling["status"] if ceiling else "not_requested"

    report = {
        "schema_version": "clinical-nlp-us014-llm-benchmark-v1",
        "status": "completed" if small_completed else "blocked",
        "dataset": {
            "root": args.root,
            "splits": list(splits),
            "official_test_usage": "forbidden",
            "public_input_zip_used": False,
        },
        "rule_baseline": rule,
        "model_runs": model_runs,
        "assertion_benchmark_table": table,
        "decision": {
            "production_assertion_path": "rule",
            "llm_role": "self_hosted_confidence_gated_fallback_ablation",
            "selected_model_for_default": None,
            "reason": (
                "The rule baseline is perfect on the current internal fixture; "
                "an LLM arm cannot demonstrate an improvement and therefore "
                "does not replace the production default."
            ),
            "fallback_threshold_status": "initial_heuristic; US-016 owns tuning",
        },
        "quality_ceiling": {
            "status": ceiling_status,
            "deferred": ceiling_status == "deferred",
        },
        "acceptance": {
            "small_model_executed": small_completed,
            "small_model_strict_outputs_valid": small_valid,
            "ceiling_attempted_or_explicitly_deferred": ceiling_status
            in {"completed", "blocked", "deferred"},
            "passed": small_completed and small_valid,
        },
    }
    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if report["acceptance"]["passed"] else 1


def _run_model_benchmarks(
    args: argparse.Namespace,
    splits: tuple[str, ...],
) -> list[dict[str, Any]]:
    paths = {
        "small": Path(args.small_model_path),
        "quality_ceiling": Path(args.ceiling_model_path),
    }
    runs: list[dict[str, Any]] = []
    for config in MODEL_CONFIGS:
        role = str(config["role"])
        if role == "quality_ceiling" and args.skip_ceiling:
            runs.append(
                {
                    **config,
                    "status": "deferred",
                    "blocker": "explicit --skip-ceiling lab-budget choice",
                    "assertion_arms": {},
                }
            )
            continue
        model_path = paths[role]
        if not model_path.is_dir():
            runs.append(
                {
                    **config,
                    "status": "blocked",
                    "blocker": f"local model directory missing: {model_path}",
                    "assertion_arms": {},
                }
            )
            continue

        backend = LocalTransformersLLM(
            model_path,
            model_name=str(config["model_name"]),
            device=args.device,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
        )
        load_started = time.perf_counter()
        try:
            backend.load()
            _synchronize(args.device)
            load_ms = (time.perf_counter() - load_started) * 1000.0
            measured_parameters = backend.parameter_count
            if measured_parameters != config["parameter_count"]:
                raise RuntimeError(
                    f"parameter count mismatch: {measured_parameters} != "
                    f"{config['parameter_count']}"
                )
            arms = {
                method: evaluate_assertion_method(
                    method=method,
                    root=args.root,
                    terminology_root=args.terminology_root,
                    splits=splits,
                    model_path=model_path,
                    model_name=str(config["model_name"]),
                    device=args.device,
                    confidence_threshold=args.confidence_threshold,
                    max_input_tokens=args.max_input_tokens,
                    max_new_tokens=args.max_new_tokens,
                    generator=backend,
                )
                for method in (
                    LLM_ASSERTION_METHOD,
                    GATED_LLM_ASSERTION_METHOD,
                )
            }
            runs.append(
                {
                    **config,
                    "status": "completed",
                    "model_path": str(model_path),
                    "load_latency_ms": load_ms,
                    "measured_parameter_count": measured_parameters,
                    "uses_external_api": False,
                    "local_files_only": True,
                    "assertion_arms": arms,
                }
            )
        except Exception as exc:  # record ceiling OOM/resource blocker honestly.
            runs.append(
                {
                    **config,
                    "status": "blocked",
                    "model_path": str(model_path),
                    "blocker": f"{type(exc).__name__}: {exc}",
                    "oom": "out of memory" in str(exc).casefold(),
                    "assertion_arms": {},
                }
            )
        finally:
            backend.unload()
            del backend
            gc.collect()
            _empty_cuda_cache(args.device)
    return runs


def _assertion_table_row(
    model_role: str,
    method: str,
    report: dict[str, Any],
) -> dict[str, Any]:
    metrics = report["assertion_metrics"]
    per_label = metrics["eligible_per_label"]
    adapter = report["adapter"]
    return {
        "model_role": model_role,
        "method": method,
        "assertions_score": report["official_score_simulator"]["overall"][
            "assertions_score"
        ],
        "eligible_assertions_score": metrics["eligible_assertions_score"],
        "micro_f1": metrics["micro"]["f1"],
        "macro_f1": metrics["macro_f1"],
        "supported_macro_f1": metrics["supported_macro_f1"],
        "exact_match_rate": metrics["exact_match_rate"],
        "per_label_f1": {
            label: row["f1"] for label, row in per_label.items()
        },
        "fallback_invocation_rate": adapter["fallback_invocation_rate"],
        "json_schema_validity_rate": adapter["json_schema_validity_rate"],
        "batch_id_integrity_failure_rate": adapter[
            "batch_id_integrity_failure_rate"
        ],
        "latency_p50_ms": adapter["runtime"]["latency_p50_ms"],
        "latency_p95_ms": adapter["runtime"]["latency_p95_ms"],
        "average_generated_tokens": adapter["runtime"][
            "average_generated_tokens"
        ],
        "peak_vram_bytes": adapter["runtime"]["peak_vram_bytes"],
    }


def _synchronize(device: str) -> None:
    if device != "cuda":
        return
    import torch  # noqa: PLC0415

    torch.cuda.synchronize()


def _empty_cuda_cache(device: str) -> None:
    if device != "cuda":
        return
    import torch  # noqa: PLC0415

    torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
