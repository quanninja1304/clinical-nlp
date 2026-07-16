"""Measure US-014 CUDA execution with all neural pipeline models resident.

The benchmark intentionally executes one representative operation through the
public local-only interface of US-013, US-015, US-017, and US-014 while retaining
all four models on the same CUDA device.  It is runtime evidence, not a quality
evaluation and does not read ``input.zip``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.extraction.neural import (  # noqa: E402
    DEFAULT_NEURAL_MODEL_PATH,
    load_local_ner_components,
)
from clinical_nlp.linking.cross_encoder import (  # noqa: E402
    DEFAULT_CROSS_ENCODER_MODEL_PATH,
    CrossEncoderPair,
    LocalCrossEncoderScorer,
)
from clinical_nlp.linking.embedding import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL_PATH,
    TransformerTextEncoder,
)
from clinical_nlp.llm import (  # noqa: E402
    DEFAULT_SMALL_LLM_PATH,
    LocalTransformersLLM,
    StrictJSONError,
    parse_strict_json_object,
)
from clinical_nlp.terminology import ICD10  # noqa: E402


SCHEMA_VERSION = "clinical-nlp-us014-coresidency-v1"
DEFAULT_LLM_MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
REPRESENTATIVE_TEXT = (
    "Bệnh nhân được chẩn đoán viêm phổi và đang dùng paracetamol 500 mg."
)


class CoResidencyBenchmarkError(RuntimeError):
    """Raised when real co-resident execution cannot be completed."""

    def __init__(self, code: str, message: str, *, component: str | None = None):
        self.code = code
        self.component = component
        super().__init__(message)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Co-load and execute US-013 NER, US-015 embedding, US-017 "
            "cross-encoder, and the selected US-014 LLM on CUDA."
        )
    )
    parser.add_argument("--ner-model-path", default=str(DEFAULT_NEURAL_MODEL_PATH))
    parser.add_argument(
        "--embedding-model-path", default=str(DEFAULT_EMBEDDING_MODEL_PATH)
    )
    parser.add_argument(
        "--cross-encoder-model-path",
        default=str(DEFAULT_CROSS_ENCODER_MODEL_PATH),
    )
    parser.add_argument("--llm-model-path", default=str(DEFAULT_SMALL_LLM_PATH))
    parser.add_argument("--llm-model-name", default=DEFAULT_LLM_MODEL_NAME)
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--nvidia-smi-sample-interval-ms", type=int, default=100)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.gpu_index < 0:
        parser.error("gpu index must be non-negative")
    if args.max_input_tokens < 1 or args.max_new_tokens < 1:
        parser.error("token limits must be positive")
    if args.nvidia_smi_sample_interval_ms < 20:
        parser.error("nvidia-smi sample interval must be at least 20 ms")

    try:
        _preflight_artifacts(args)
        report = _benchmark(args)
    except Exception as error:  # noqa: BLE001 - CLI must fail as structured JSON.
        payload = _error_payload(error, gpu_index=args.gpu_index)
        print(json.dumps(payload, ensure_ascii=True, sort_keys=True), file=sys.stderr)
        return 2

    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


def _preflight_artifacts(args: argparse.Namespace) -> None:
    artifacts = (
        ("us013_ner", Path(args.ner_model_path)),
        ("us015_embedding", Path(args.embedding_model_path)),
        ("us017_cross_encoder", Path(args.cross_encoder_model_path)),
        ("us014_llm", Path(args.llm_model_path)),
    )
    for component, path in artifacts:
        _require_model_artifact(component, path)


def _require_model_artifact(component: str, path: Path) -> None:
    if not path.is_dir():
        raise CoResidencyBenchmarkError(
            "us014_model_artifact_missing",
            f"local model directory does not exist: {path}",
            component=component,
        )
    if not (path / "config.json").is_file():
        raise CoResidencyBenchmarkError(
            "us014_model_artifact_incomplete",
            f"local model config is missing: {path / 'config.json'}",
            component=component,
        )

    index_path = path / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = payload["weight_map"]
            if not isinstance(weight_map, dict):
                raise TypeError("weight_map must be an object")
            shard_names = sorted(set(str(name) for name in weight_map.values()))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise CoResidencyBenchmarkError(
                "us014_model_artifact_incomplete",
                f"invalid safetensors index {index_path}: {error}",
                component=component,
            ) from error
        missing_shards = [name for name in shard_names if not (path / name).is_file()]
        if not shard_names or missing_shards:
            detail = ", ".join(missing_shards) if missing_shards else "empty weight map"
            raise CoResidencyBenchmarkError(
                "us014_model_artifact_incomplete",
                f"local model shards are incomplete in {path}: {detail}",
                component=component,
            )
        return

    has_weights = any(path.glob("*.safetensors")) or any(path.glob("pytorch_model*.bin"))
    if not has_weights:
        raise CoResidencyBenchmarkError(
            "us014_model_artifact_incomplete",
            f"local model weights are missing from: {path}",
            component=component,
        )


def _benchmark(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - environment-specific guard.
        raise CoResidencyBenchmarkError(
            "us014_runtime_dependency_missing", "torch is required"
        ) from error
    if not torch.cuda.is_available():
        raise CoResidencyBenchmarkError(
            "us014_cuda_unavailable", "CUDA was requested but is unavailable"
        )
    if args.gpu_index >= torch.cuda.device_count():
        raise CoResidencyBenchmarkError(
            "us014_cuda_unavailable",
            f"CUDA device index {args.gpu_index} is unavailable",
        )

    device = f"cuda:{args.gpu_index}"
    torch.cuda.set_device(args.gpu_index)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(args.gpu_index)

    monitor = _NvidiaSmiMonitor(
        gpu_index=args.gpu_index,
        interval_seconds=args.nvidia_smi_sample_interval_ms / 1000.0,
    )
    monitor.start()
    memory_samples: list[dict[str, Any]] = []
    components: dict[str, dict[str, Any]] = {}

    # Retain all model-owning objects until after the final memory snapshot.
    ner_tokenizer: Any | None = None
    ner_model: Any | None = None
    embedding_encoder: TransformerTextEncoder | None = None
    cross_encoder: LocalCrossEncoderScorer | None = None
    llm: LocalTransformersLLM | None = None

    try:
        load_ms, loaded = _timed_cuda(
            torch,
            device,
            lambda: load_local_ner_components(args.ner_model_path),
        )
        ner_tokenizer, ner_model, _ = loaded
        move_ms, ner_model = _timed_cuda(
            torch, device, lambda: ner_model.to(device).eval()
        )
        ner_inputs = ner_tokenizer(
            REPRESENTATIVE_TEXT,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        ner_inputs = {key: value.to(device) for key, value in ner_inputs.items()}
        execution_ms, ner_output = _timed_cuda(
            torch,
            device,
            lambda: _run_ner(torch, ner_model, ner_inputs),
        )
        components["us013_ner"] = {
            "path": str(args.ner_model_path),
            "loaded": True,
            "executed": True,
            "parameter_count": _parameter_count(ner_model),
            "load_latency_ms": load_ms + move_ms,
            "execution_latency_ms": execution_ms,
            "output_logits_shape": list(ner_output.logits.shape),
            "local_files_only": True,
        }
        del ner_output
        memory_samples.append(
            _torch_memory_snapshot(torch, args.gpu_index, "after_us013_ner")
        )

        embedding_encoder = TransformerTextEncoder(
            args.embedding_model_path,
            device=device,
            batch_size=2,
            max_length=128,
        )
        embedding_load_ms, embedding_metadata = _timed_cuda(
            torch, device, embedding_encoder.runtime_metadata
        )
        embedding_execution_ms, embeddings = _timed_cuda(
            torch,
            device,
            lambda: embedding_encoder.encode(("viêm phổi", "paracetamol 500 mg")),
        )
        components["us015_embedding"] = {
            **embedding_metadata,
            "loaded": True,
            "executed": True,
            "load_latency_ms": embedding_load_ms,
            "execution_latency_ms": embedding_execution_ms,
            "encoded_text_count": int(embeddings.shape[0]),
            "embedding_dimension": int(embeddings.shape[1]),
            "local_files_only": True,
        }
        memory_samples.append(
            _torch_memory_snapshot(torch, args.gpu_index, "after_us015_embedding")
        )

        cross_encoder = LocalCrossEncoderScorer(
            args.cross_encoder_model_path,
            device=device,
            batch_size=1,
            max_length=256,
        )
        cross_load_ms, cross_metadata = _timed_cuda(
            torch, device, cross_encoder.runtime_metadata
        )
        pair = CrossEncoderPair(
            code="J18",
            terminology=ICD10,
            pair_a=(
                "mention: viêm phổi\ncontext: Bệnh nhân được chẩn đoán viêm phổi."
            ),
            pair_b="code: J18\nname: Viêm phổi\ndescription: unavailable",
            retrieval_score=1.0,
            retrieval_evidence="us014_coresidency_probe",
        )
        cross_execution_ms, cross_scores = _timed_cuda(
            torch, device, lambda: cross_encoder.score((pair,))
        )
        components["us017_cross_encoder"] = {
            **cross_metadata,
            "loaded": True,
            "executed": True,
            "load_latency_ms": cross_load_ms,
            "execution_latency_ms": cross_execution_ms,
            "pair_count": 1,
            "score_count": len(cross_scores),
            "local_files_only": True,
        }
        memory_samples.append(
            _torch_memory_snapshot(torch, args.gpu_index, "after_us017_cross_encoder")
        )

        llm = LocalTransformersLLM(
            args.llm_model_path,
            model_name=args.llm_model_name,
            # LocalTransformersLLM deliberately exposes only the portable
            # "cuda" device name.  set_device above selects --gpu-index.
            device="cuda",
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
        )
        llm_load_ms, _ = _timed_cuda(torch, device, llm.load)
        llm_system_prompt = (
            "Return exactly one JSON object and no markdown, explanation, or "
            "reasoning trace."
        )
        llm_user_prompt = 'Runtime probe. Return exactly {"probe":true}.'
        llm_wall_ms, generation = _timed_cuda(
            torch,
            device,
            lambda: llm.generate(
                llm_system_prompt,
                llm_user_prompt,
                max_new_tokens=args.max_new_tokens,
            ),
        )
        json_valid = True
        json_error: str | None = None
        try:
            parse_strict_json_object(generation.text)
        except StrictJSONError as error:
            json_valid = False
            json_error = str(error)
        components["us014_llm"] = {
            "model_name": llm.model_name,
            "path": str(args.llm_model_path),
            "loaded": llm.loaded,
            "executed": True,
            "parameter_count": llm.parameter_count,
            "load_latency_ms": llm_load_ms,
            "execution_wall_latency_ms": llm_wall_ms,
            "generation_latency_ms": generation.latency_milliseconds,
            "input_tokens": generation.input_tokens,
            "generated_tokens": generation.generated_tokens,
            "output_characters": len(generation.text),
            "strict_json_valid": json_valid,
            "strict_json_error": json_error,
            "reasoning_trace_detected": "<think" in generation.text.casefold(),
            "reported_generation_peak_vram_bytes": generation.peak_vram_bytes,
            "non_thinking": True,
            "local_files_only": True,
            "uses_external_api": False,
        }
        memory_samples.append(
            _torch_memory_snapshot(torch, args.gpu_index, "after_us014_llm")
        )
        _synchronize(torch, device)
        final_memory = _torch_memory_snapshot(torch, args.gpu_index, "final")
        memory_samples.append(final_memory)
    except Exception:
        monitor.stop()
        raise

    nvidia_smi = monitor.stop()
    peak_allocated = max(
        int(sample["peak_allocated_bytes"]) for sample in memory_samples
    )
    peak_reserved = max(int(sample["peak_reserved_bytes"]) for sample in memory_samples)
    component_latencies = [
        float(component.get("execution_latency_ms", 0.0))
        for component in components.values()
        if "execution_latency_ms" in component
    ]
    component_latencies.append(
        float(components["us014_llm"]["generation_latency_ms"])
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "verified",
        "device": {
            "requested": args.device,
            "cuda_index": args.gpu_index,
            "name": torch.cuda.get_device_name(args.gpu_index),
            "total_memory_bytes": int(
                torch.cuda.get_device_properties(args.gpu_index).total_memory
            ),
        },
        "representative_workload": {
            "source": "hard-coded synthetic clinical runtime probe",
            "public_test_used": False,
            "input_zip_used": False,
            "one_execution_per_component": True,
        },
        "components": components,
        "latency": {
            "component_execution_p50_ms": statistics.median(component_latencies),
            "component_execution_p95_ms": _percentile(component_latencies, 0.95),
            "llm_batch_call_ms": components["us014_llm"][
                "generation_latency_ms"
            ],
        },
        "generated_tokens": components["us014_llm"]["generated_tokens"],
        "vram": {
            "peak_torch_allocated_bytes": peak_allocated,
            "peak_torch_reserved_bytes": peak_reserved,
            "final_torch_allocated_bytes": final_memory["current_allocated_bytes"],
            "final_torch_reserved_bytes": final_memory["current_reserved_bytes"],
            "samples": memory_samples,
            "note": (
                "overall Torch peak is the maximum recorded across component "
                "boundaries because the public LLM generator resets CUDA peak stats"
            ),
        },
        "nvidia_smi": nvidia_smi,
        "oom_occurrences": 0,
        "acceptance": {
            "all_components_loaded": all(
                bool(component["loaded"]) for component in components.values()
            ),
            "all_components_executed": all(
                bool(component["executed"]) for component in components.values()
            ),
            "component_count": len(components),
            "normal_inference_network_required": False,
            "uses_external_api": False,
        },
    }


def _run_ner(torch: Any, model: Any, inputs: dict[str, Any]) -> Any:
    with torch.inference_mode():
        return model(**inputs)


def _parameter_count(model: Any) -> int:
    return sum(int(parameter.numel()) for parameter in model.parameters())


def _timed_cuda(
    torch: Any,
    device: str,
    operation: Callable[[], Any],
) -> tuple[float, Any]:
    _synchronize(torch, device)
    started = time.perf_counter()
    result = operation()
    _synchronize(torch, device)
    return (time.perf_counter() - started) * 1000.0, result


def _synchronize(torch: Any, device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _torch_memory_snapshot(torch: Any, gpu_index: int, label: str) -> dict[str, Any]:
    return {
        "label": label,
        "current_allocated_bytes": int(torch.cuda.memory_allocated(gpu_index)),
        "current_reserved_bytes": int(torch.cuda.memory_reserved(gpu_index)),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(gpu_index)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(gpu_index)),
    }


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= percentile <= 1.0:
        raise ValueError("percentile must be in [0, 1]")
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _parse_nvidia_smi_csv(output: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 5:
            raise ValueError(f"unexpected nvidia-smi CSV row: {line}")
        index, name, driver, total, used = fields
        rows.append(
            {
                "index": int(index),
                "name": name,
                "driver_version": driver,
                "memory_total_mib": int(total),
                "memory_used_mib": int(used),
            }
        )
    return rows


def _nvidia_smi_snapshot(gpu_index: int) -> dict[str, Any]:
    command = [
        "nvidia-smi",
        f"--id={gpu_index}",
        "--query-gpu=index,name,driver_version,memory.total,memory.used",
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
    except (OSError, subprocess.TimeoutExpired) as error:
        return {
            "command": " ".join(command),
            "returncode": None,
            "gpus": [],
            "error": f"{type(error).__name__}: {error}",
        }
    try:
        rows = _parse_nvidia_smi_csv(completed.stdout) if completed.returncode == 0 else []
        parse_error = None
    except (TypeError, ValueError) as error:
        rows = []
        parse_error = f"{type(error).__name__}: {error}"
    return {
        "command": " ".join(command),
        "returncode": completed.returncode,
        "gpus": rows,
        "error": parse_error or completed.stderr.strip() or None,
    }


@dataclass
class _NvidiaSmiMonitor:
    gpu_index: int
    interval_seconds: float
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None
    samples: list[dict[str, Any]] = field(default_factory=list)
    _stop_event: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    _stopped: bool = field(default=False, init=False)

    def start(self) -> None:
        self.before = _nvidia_smi_snapshot(self.gpu_index)
        self.samples.append(self.before)
        self._thread = threading.Thread(
            target=self._sample_loop,
            name="us014-nvidia-smi-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        if not self._stopped:
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=max(2.0, self.interval_seconds * 4))
            self.after = _nvidia_smi_snapshot(self.gpu_index)
            self.samples.append(self.after)
            self._stopped = True
        valid = [
            snapshot["gpus"][0]
            for snapshot in self.samples
            if snapshot.get("gpus")
        ]
        peak = (
            max(valid, key=lambda row: int(row["memory_used_mib"])) if valid else None
        )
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
            self.samples.append(_nvidia_smi_snapshot(self.gpu_index))


def _error_payload(error: Exception, *, gpu_index: int) -> dict[str, Any]:
    message = f"{type(error).__name__}: {error}"
    lowered = message.casefold()
    oom = "out of memory" in lowered or "cuda oom" in lowered
    code = getattr(error, "code", None)
    if not isinstance(code, str) or not code:
        code = "us014_coresidency_cuda_oom" if oom else "us014_coresidency_unavailable"
    component = getattr(error, "component", None)
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "error",
        "error": {
            "code": code,
            "component": component,
            "message": message,
        },
        "oom_occurrences": 1 if oom else 0,
        "nvidia_smi_after_error": _nvidia_smi_snapshot(gpu_index),
    }


if __name__ == "__main__":
    raise SystemExit(main())
