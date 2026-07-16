"""Runtime evidence helpers for the local private-like stress benchmark."""

from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass, field
from typing import Any


def nvidia_smi_snapshot(gpu_index: int = 0) -> dict[str, Any]:
    """Return one bounded, machine-readable GPU snapshot without failing eval."""

    command = [
        "nvidia-smi",
        f"--id={gpu_index}",
        "--query-gpu=index,name,driver_version,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "command": " ".join(command),
            "returncode": None,
            "gpus": [],
            "error": f"{type(exc).__name__}: {exc}",
        }

    rows: list[dict[str, Any]] = []
    parse_error: str | None = None
    if completed.returncode == 0:
        try:
            for raw_line in completed.stdout.splitlines():
                if not raw_line.strip():
                    continue
                fields = [field.strip() for field in raw_line.split(",")]
                if len(fields) != 6:
                    raise ValueError(f"unexpected nvidia-smi row: {raw_line}")
                index, name, driver, total, used, free = fields
                rows.append(
                    {
                        "index": int(index),
                        "name": name,
                        "driver_version": driver,
                        "memory_total_mib": int(total),
                        "memory_used_mib": int(used),
                        "memory_free_mib": int(free),
                    }
                )
        except (TypeError, ValueError) as exc:
            rows = []
            parse_error = f"{type(exc).__name__}: {exc}"
    return {
        "command": " ".join(command),
        "returncode": completed.returncode,
        "gpus": rows,
        "error": parse_error or completed.stderr.strip() or None,
    }


@dataclass
class NvidiaSmiMonitor:
    """Sample total GPU use while all stress arms execute."""

    gpu_index: int = 0
    interval_seconds: float = 0.1
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None
    samples: list[dict[str, Any]] = field(default_factory=list)
    _stop_event: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    _stopped: bool = field(default=False, init=False)

    def start(self) -> None:
        if self.interval_seconds < 0.02:
            raise ValueError("nvidia-smi sampling interval must be at least 20 ms")
        self.before = nvidia_smi_snapshot(self.gpu_index)
        self.samples.append(self.before)
        self._thread = threading.Thread(
            target=self._sample_loop,
            name="stress-eval-nvidia-smi-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        if not self._stopped:
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=max(2.0, self.interval_seconds * 4))
            self.after = nvidia_smi_snapshot(self.gpu_index)
            self.samples.append(self.after)
            self._stopped = True
        valid = [sample["gpus"][0] for sample in self.samples if sample.get("gpus")]
        peak = max(valid, key=lambda row: int(row["memory_used_mib"])) if valid else None
        return {
            "before": self.before,
            "after": self.after,
            "sample_interval_ms": self.interval_seconds * 1000.0,
            "sample_count": len(self.samples),
            "peak_memory_used_mib": (
                int(peak["memory_used_mib"]) if peak is not None else None
            ),
            "peak_sample": peak,
        }

    def _sample_loop(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            self.samples.append(nvidia_smi_snapshot(self.gpu_index))


__all__ = ["NvidiaSmiMonitor", "nvidia_smi_snapshot"]
