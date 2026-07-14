"""Run the complete US-015 embedding candidate-retrieval verification bundle."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EMBEDDING_ROOT = "models/us015-multilingual-embedding"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify US-015 end to end.")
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
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--allow-alias-fallback",
        action="store_true",
        help=(
            "Run an explicitly marked alias fallback smoke check when embedding "
            "artifacts are unavailable. Strict verification is the default."
        ),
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
    )
    fallback_args = ("--allow-alias-fallback",) if args.allow_alias_fallback else ()
    commands: tuple[tuple[str, ...], ...] = (
        (python, "-m", "pytest", "tests/test_embedding_retrieval.py"),
        (python, "-m", "pytest", "tests/test_us015_verification.py"),
        (
            python,
            "scripts/build_embedding_indexes.py",
            "--terminology-root",
            args.terminology_root,
            "--model-path",
            args.embedding_model_path,
            "--output-dir",
            args.embedding_index_root,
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
            "scripts/verify/calibrate_embedding_thresholds.py",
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
        ),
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
            "embedding",
            *common_eval_args,
            *fallback_args,
        ),
        (
            python,
            "scripts/verify/eval_candidate_linking.py",
            "--method",
            "combined",
            *common_eval_args,
            *fallback_args,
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
