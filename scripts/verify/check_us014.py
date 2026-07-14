"""Run the complete US-014 local LLM verification bundle."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/training")
    parser.add_argument("--terminology-root", default="data/terminology/minimal")
    parser.add_argument(
        "--small-model-path",
        default="models/us014-self-hosted-llm/qwen3-4b-instruct-2507",
    )
    parser.add_argument(
        "--ceiling-model-path",
        default="models/us014-self-hosted-llm/qwen3-8b",
    )
    parser.add_argument(
        "--cross-encoder-model-path",
        default="models/us017-cross-encoder/checkpoint-final",
    )
    parser.add_argument(
        "--device",
        choices=("cuda",),
        default="cuda",
        help=(
            "The complete story bundle includes the mandatory GPU co-residency "
            "benchmark and therefore supports CUDA only. Run individual eval "
            "commands directly for CPU smoke checks."
        ),
    )
    parser.add_argument(
        "--skip-ceiling",
        action="store_true",
        help="Explicitly defer only the 8B ceiling run; the 4B run remains required.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    python = sys.executable
    benchmark_args = ("--skip-ceiling",) if args.skip_ceiling else ()
    commands: tuple[tuple[str, ...], ...] = (
        (
            python,
            "-m",
            "pytest",
            "tests",
        ),
        (python, "scripts/verify/check_runtime_constraints.py"),
        (
            python,
            "scripts/verify/check_test_set_leakage.py",
            "--root",
            args.root,
            "--scope",
            "llm_adapter",
        ),
        (
            python,
            "scripts/verify/eval_assertions.py",
            "--method",
            "rule",
            "--root",
            args.root,
            "--terminology-root",
            args.terminology_root,
        ),
        (
            python,
            "scripts/verify/eval_assertions.py",
            "--method",
            "llm",
            "--root",
            args.root,
            "--terminology-root",
            args.terminology_root,
            "--model-path",
            args.small_model_path,
            "--device",
            args.device,
        ),
        (
            python,
            "scripts/verify/eval_assertions.py",
            "--method",
            "gated_llm",
            "--root",
            args.root,
            "--terminology-root",
            args.terminology_root,
            "--model-path",
            args.small_model_path,
            "--device",
            args.device,
        ),
        (
            python,
            "scripts/verify/eval_llm_adapter_benchmark.py",
            "--root",
            args.root,
            "--terminology-root",
            args.terminology_root,
            "--small-model-path",
            args.small_model_path,
            "--ceiling-model-path",
            args.ceiling_model_path,
            "--device",
            args.device,
            *benchmark_args,
        ),
        (
            python,
            "scripts/verify/eval_candidate_linking.py",
            "--method",
            "llm_vs_cross_encoder",
            "--root",
            args.root,
            "--terminology-root",
            args.terminology_root,
            "--device",
            args.device,
            "--cross-encoder-model-path",
            args.cross_encoder_model_path,
            "--cross-encoder-device",
            args.device,
            "--llm-model-path",
            args.small_model_path,
            "--llm-device",
            args.device,
        ),
        (
            python,
            "scripts/verify/measure_pipeline_coresidency_vram.py",
            "--llm-model-path",
            args.small_model_path,
            "--cross-encoder-model-path",
            args.cross_encoder_model_path,
            "--device",
            args.device,
        ),
        ("git", "diff", "--check"),
    )
    for command in commands:
        returncode = _run(command)
        if returncode:
            return returncode
    return 0


def _run(command: Sequence[str]) -> int:
    print(f"Running: {' '.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
