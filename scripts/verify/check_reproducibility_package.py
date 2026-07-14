"""Validate reproducibility docs, manifests, pins, and clean rehearsal commands."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.reproducibility import (  # noqa: E402
    REHEARSAL_COMMANDS,
    validate_reproducibility_package,
)


def main() -> int:
    package_report = validate_reproducibility_package(PROJECT_ROOT)
    rehearsal = _run_rehearsal()
    report = {
        "passed": package_report["passed"] and all(item["returncode"] == 0 for item in rehearsal),
        "package": package_report,
        "rehearsal": rehearsal,
    }
    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def _run_rehearsal() -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for command in REHEARSAL_COMMANDS:
        results.append(_run_command(command))

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        input_dir = root / "test" / "input"
        output_dir = root / "output"
        zip_path = root / "output.zip"
        log_path = root / "batch_inference_errors.jsonl"
        input_dir.mkdir(parents=True)
        (input_dir / "1.txt").write_text(
            "Chan doan viem phoi, dung aspirin.",
            encoding="utf-8",
        )
        (input_dir / "2.txt").write_text("", encoding="utf-8")

        batch_command = (
            "python",
            "scripts/run_batch_inference.py",
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
            "--zip-path",
            str(zip_path),
            "--log-path",
            str(log_path),
        )
        validate_command = (
            "python",
            "scripts/verify/check_submission_package.py",
            str(zip_path),
            "--input-dir",
            str(input_dir),
        )
        results.append(_run_command(batch_command))
        results.append(_run_command(validate_command))
    return results


def _run_command(command: Sequence[str]) -> dict[str, object]:
    resolved_command = (
        (sys.executable, *command[1:])
        if command and command[0] == "python"
        else tuple(command)
    )
    result = subprocess.run(
        resolved_command,
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "command": " ".join(command),
        "interpreter": resolved_command[0],
        "returncode": result.returncode,
        "stdout_tail": result.stdout[-600:],
        "stderr_tail": result.stderr[-600:],
    }


if __name__ == "__main__":
    raise SystemExit(main())
