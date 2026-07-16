"""Run the complete US-013 neural NER verification bundle."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = "models/us013-neural-ner/checkpoint-final"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify US-013 end to end.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)

    python = sys.executable
    commands: tuple[tuple[str, ...], ...] = (
        (python, "-m", "pytest", "tests/test_ner_neural.py"),
        (python, "scripts/verify/check_training_data.py"),
        (python, "scripts/verify/check_test_set_leakage.py", "--scope", "training"),
        (python, "scripts/verify/check_runtime_constraints.py"),
        (
            python,
            "scripts/verify/eval_extraction.py",
            "--model",
            "neural",
            "--model-path",
            args.model_path,
            "--device",
            args.device,
        ),
        (
            python,
            "scripts/verify/eval_extraction.py",
            "--model",
            "rule_neural_hybrid",
            "--model-path",
            args.model_path,
            "--device",
            args.device,
        ),
        (
            python,
            "scripts/verify/benchmark_ner_ablation.py",
            "--model-path",
            args.model_path,
            "--device",
            args.device,
        ),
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
