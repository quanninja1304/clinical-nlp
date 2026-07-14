"""Shared local-only text-generation adapter for small self-hosted LLMs.

The adapter deliberately knows nothing about assertions, entities, or
terminology codes.  Task-specific modules own prompts and schema validation.
Normal inference is strict-offline: only an already-provisioned local model
directory may be loaded.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


DEFAULT_SMALL_LLM_PATH = Path(
    "models/us014-self-hosted-llm/qwen3-4b-instruct-2507"
)
DEFAULT_CEILING_LLM_PATH = Path("models/us014-self-hosted-llm/qwen3-8b")


class LLMAdapterError(RuntimeError):
    """Base error for a local generation failure."""


class LLMUnavailableError(LLMAdapterError):
    """Raised when the requested local model or runtime is unavailable."""


class LLMInputTooLongError(LLMAdapterError):
    """Raised instead of silently truncating a structured task prompt."""


class StrictJSONError(ValueError):
    """Raised when generated text is not one unambiguous JSON object."""


@dataclass(frozen=True)
class GenerationResult:
    """One completed local generation call and its measured runtime data."""

    text: str
    input_tokens: int
    generated_tokens: int
    latency_seconds: float
    peak_vram_bytes: int
    model_name: str

    @property
    def latency_milliseconds(self) -> float:
        return self.latency_seconds * 1000.0


class LLMGenerator(Protocol):
    """Minimal task-neutral interface consumed by assertion/rerank adapters."""

    model_name: str

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        """Generate one response for one document-sized task request."""


class LocalTransformersLLM:
    """Lazy, local-files-only Transformers causal-LM backend.

    The Qwen chat-template hard switch is always supplied.  It is required for
    Qwen3 thinking-capable checkpoints and harmless for the selected 4B
    Instruct-2507 checkpoint, which only supports non-thinking mode.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_SMALL_LLM_PATH,
        *,
        model_name: str | None = None,
        device: str = "cuda",
        max_input_tokens: int = 4096,
        max_new_tokens: int = 256,
    ):
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        if max_input_tokens < 1 or max_new_tokens < 1:
            raise ValueError("token limits must be positive")
        self.model_path = Path(model_path)
        self.model_name = model_name or self.model_path.name
        self.device = device
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def parameter_count(self) -> int | None:
        if self._model is None:
            return None
        return sum(int(parameter.numel()) for parameter in self._model.parameters())

    def load(self) -> None:
        """Load the checkpoint once, without any network fallback."""

        if self.loaded:
            return
        if not self.model_path.is_dir():
            raise LLMUnavailableError(
                f"local LLM directory does not exist: {self.model_path}"
            )
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - exercised in clean envs.
            raise LLMUnavailableError(
                "torch and transformers are required for local LLM inference"
            ) from exc

        if self.device == "cuda" and not torch.cuda.is_available():
            raise LLMUnavailableError("CUDA was requested but is not available")

        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                local_files_only=True,
                trust_remote_code=False,
            )
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                local_files_only=True,
                trust_remote_code=False,
                dtype=dtype,
                low_cpu_mem_usage=True,
                device_map={"": self.device},
            )
        except Exception as exc:  # noqa: BLE001 - normalize optional runtime errors.
            raise LLMUnavailableError(
                f"could not load local LLM from {self.model_path}: {exc}"
            ) from exc

        model.eval()
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        self.load()
        assert self._torch is not None
        assert self._tokenizer is not None
        assert self._model is not None
        torch = self._torch
        tokenizer = self._tokenizer
        model = self._model

        messages = (
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        )
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = tokenizer(
            rendered,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_tokens = int(encoded["input_ids"].shape[-1])
        if input_tokens > self.max_input_tokens:
            raise LLMInputTooLongError(
                f"structured prompt has {input_tokens} tokens; "
                f"limit is {self.max_input_tokens}"
            )
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        output_limit = max_new_tokens or self.max_new_tokens
        if output_limit < 1:
            raise ValueError("max_new_tokens must be positive")

        if self.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=output_limit,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            if self.device == "cuda":
                torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001 - caller must fall back atomically.
            raise LLMAdapterError(f"local generation failed: {exc}") from exc
        elapsed = time.perf_counter() - started

        output_ids = generated[0, input_tokens:]
        response = tokenizer.decode(output_ids, skip_special_tokens=True)
        peak_vram = (
            int(torch.cuda.max_memory_allocated()) if self.device == "cuda" else 0
        )
        return GenerationResult(
            text=response,
            input_tokens=input_tokens,
            generated_tokens=int(output_ids.shape[-1]),
            latency_seconds=elapsed,
            peak_vram_bytes=peak_vram,
            model_name=self.model_name,
        )

    def unload(self) -> None:
        """Release model references and the CUDA caching allocator."""

        torch = self._torch
        self._model = None
        self._tokenizer = None
        self._torch = None
        if torch is not None and self.device == "cuda":
            torch.cuda.empty_cache()


def parse_strict_json_object(text: str) -> dict[str, Any]:
    """Parse exactly one JSON object, rejecting duplicates and reasoning text."""

    if not isinstance(text, str):
        raise StrictJSONError("generated response must be text")
    stripped = text.strip()
    if not stripped:
        raise StrictJSONError("generated response is empty")
    if "<think" in stripped.casefold() or "</think" in stripped.casefold():
        raise StrictJSONError("reasoning traces are forbidden")

    def reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise StrictJSONError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise StrictJSONError(f"non-finite JSON value is forbidden: {value}")

    try:
        payload = json.loads(
            stripped,
            object_pairs_hook=reject_duplicate_pairs,
            parse_constant=reject_constant,
        )
    except StrictJSONError:
        raise
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise StrictJSONError(f"response is not strict JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise StrictJSONError("top-level JSON value must be an object")
    if not _all_finite(payload):
        raise StrictJSONError("non-finite JSON number is forbidden")
    return payload


def _all_finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_all_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(_all_finite(item) for item in value)
    return True
