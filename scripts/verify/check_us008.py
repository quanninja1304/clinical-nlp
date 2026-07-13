"""Run the complete US-008 verification bundle."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    commands = [("python", "-m", "pytest", "tests/test_batch_inference.py")]
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        input_dir = root / "test" / "input"
        output_dir = root / "output"
        zip_path = root / "output.zip"
        log_path = root / "batch_inference_errors.jsonl"
        input_dir.mkdir(parents=True)
        (input_dir / "1.txt").write_text("Chan doan viem phoi, dung aspirin.", encoding="utf-8")
        (input_dir / "2.txt").write_text("", encoding="utf-8")
        (input_dir / "3.txt").write_text("Khong ghi nhan thuc the y khoa.", encoding="utf-8")
        (input_dir / "4.txt").write_text(("Benh nhan dau dau. " * 500).strip(), encoding="utf-8")

        commands.extend(
            [
                (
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
                ),
                (
                    "python",
                    "scripts/verify/check_submission_package.py",
                    str(zip_path),
                    "--input-dir",
                    str(input_dir),
                ),
            ]
        )

        for command in commands:
            print(f"Running: {' '.join(command)}")
            result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
            if result.returncode != 0:
                return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
