"""Run the complete US-017 cross-encoder verification bundle."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EMBEDDING_ROOT = "models/us015-multilingual-embedding"
DEFAULT_CROSS_ENCODER_PATH = "models/us017-cross-encoder/checkpoint-final"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify US-017 end to end.")
    parser.add_argument("--root", default="data/training")
    parser.add_argument("--terminology-root", default="data/terminology/minimal")
    parser.add_argument(
        "--embedding-model-path",
        default=f"{DEFAULT_EMBEDDING_ROOT}/model",
    )
    parser.add_argument(
        "--embedding-index-root",
        default=f"{DEFAULT_EMBEDDING_ROOT}/indexes",
    )
    parser.add_argument(
        "--cross-encoder-model-path",
        default=DEFAULT_CROSS_ENCODER_PATH,
    )
    parser.add_argument(
        "--ner-model-path",
        default="models/us013-neural-ner/checkpoint-final",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--skip-system-benchmark",
        action="store_true",
        help="Skip co-resident latency/VRAM measurement for focused CPU debugging.",
    )
    args = parser.parse_args(argv)

    python = sys.executable
    common_eval_args = (
        "--root",
        args.root,
        "--terminology-root",
        args.terminology_root,
        "--embedding-model-path",
        args.embedding_model_path,
        "--embedding-index-root",
        args.embedding_index_root,
        "--device",
        args.device,
        "--cross-encoder-model-path",
        args.cross_encoder_model_path,
        "--cross-encoder-device",
        args.device,
        "--splits",
        "dev",
    )
    commands: list[tuple[str, ...]] = [
        (
            python,
            "-m",
            "pytest",
            "tests/test_cross_encoder_reranker.py",
            "tests/test_cross_encoder_training.py",
            "tests/test_ranking_metrics.py",
            "tests/test_us017_verification.py",
        ),
        (
            python,
            "scripts/train_cross_encoder.py",
            "--validate-only",
            "--device",
            args.device,
        ),
        (
            python,
            "scripts/verify/check_test_set_leakage.py",
            "--root",
            args.root,
            "--scope",
            "candidate_linking",
        ),
        (python, "scripts/verify/check_runtime_constraints.py"),
        (
            python,
            "scripts/verify/eval_candidate_linking.py",
            "--method",
            "alias",
            *common_eval_args,
        ),
        (
            python,
            "scripts/verify/eval_candidate_linking.py",
            "--method",
            "combined",
            *common_eval_args,
        ),
        (
            python,
            "scripts/verify/calibrate_cross_encoder_thresholds.py",
            "--root",
            args.root,
            "--terminology-root",
            args.terminology_root,
            "--embedding-model-path",
            args.embedding_model_path,
            "--embedding-index-root",
            args.embedding_index_root,
            "--cross-encoder-model-path",
            args.cross_encoder_model_path,
            "--device",
            args.device,
        ),
        (
            python,
            "scripts/verify/eval_candidate_linking.py",
            "--method",
            "cross_encoder",
            *common_eval_args,
        ),
    ]
    if not args.skip_system_benchmark:
        commands.append(
            (
                python,
                "scripts/verify/benchmark_cross_encoder.py",
                "--root",
                args.root,
                "--terminology-root",
                args.terminology_root,
                "--embedding-model-path",
                args.embedding_model_path,
                "--embedding-index-root",
                args.embedding_index_root,
                "--cross-encoder-model-path",
                args.cross_encoder_model_path,
                "--ner-model-path",
                args.ner_model_path,
                "--device",
                args.device,
            )
        )

    for command in commands:
        returncode = _run(command)
        if returncode:
            return returncode

    comparison_command = (
        python,
        "scripts/verify/eval_candidate_linking.py",
        "--method",
        "llm_vs_cross_encoder",
        "--cross-encoder-model-path",
        args.cross_encoder_model_path,
    )
    return _verify_us014_comparison_or_optional_unavailable(comparison_command)


def _run(command: Sequence[str]) -> int:
    print(f"Running: {' '.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    return completed.returncode


def _verify_us014_comparison_or_optional_unavailable(
    command: Sequence[str],
) -> int:
    print(f"Running optional US-014 comparison: {' '.join(command)}", flush=True)
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    try:
        payload = json.loads(completed.stdout or completed.stderr)
    except json.JSONDecodeError:
        print(completed.stdout, end="")
        print(completed.stderr, end="", file=sys.stderr)
        print("US-014 blocker command did not emit JSON", file=sys.stderr)
        return 1
    print(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True))
    completed_comparison = (
        completed.returncode == 0
        and payload.get("status") == "completed"
        and payload.get("comparison_completed") is True
        and payload.get("acceptance", {}).get("passed") is True
    )
    optional_unavailable = (
        completed.returncode == 2
        and payload.get("status") == "error"
        and payload.get("requested_method") == "llm_vs_cross_encoder"
        and payload.get("error", {}).get("code")
        == "us014_llm_artifact_missing"
    )
    if not (completed_comparison or optional_unavailable):
        print(
            "US-014 comparison neither completed nor failed as a controlled optional dependency",
            file=sys.stderr,
        )
        return 1
    if completed_comparison:
        print("US-014 LLM/cross-encoder comparison completed.", flush=True)
    else:
        print(
            "US-014 runtime artifacts are optional for isolated US-017 verification; "
            "the comparison reported the controlled missing-model error.",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
