"""Run the complete US-005 verification bundle."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

COMMANDS = (
    ("python", "-m", "pytest", "tests/test_entity_extraction.py"),
    ("python", "scripts/verify/eval_extraction.py"),
)


def main() -> int:
    for command in COMMANDS:
        print(f"Running: {' '.join(command)}")
        result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
        if result.returncode != 0:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
