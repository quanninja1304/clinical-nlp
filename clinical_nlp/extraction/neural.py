"""Local neural NER inference with raw character-offset preservation.

The module keeps token/label alignment and BIO decoding independent from
PyTorch and Transformers.  Those optional runtime dependencies are imported
only when a local checkpoint actually has to be loaded.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ContextManager, Mapping, Sequence

from clinical_nlp.validation.official_schema import (
    OFFICIAL_ENTITY_TYPES,
    validate_file_payload,
)


DEFAULT_NEURAL_MODEL_PATH = Path("models/us013-neural-ner/checkpoint-final")
OUTSIDE_LABEL = "O"
BIO_LABELS = (OUTSIDE_LABEL,) + tuple(
    label
    for entity_type in OFFICIAL_ENTITY_TYPES
    for label in (f"B-{entity_type}", f"I-{entity_type}")
)
LABEL_TO_ID = {label: index for index, label in enumerate(BIO_LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}


class NeuralNERError(RuntimeError):
    """Base error for strict neural NER loading and inference."""


class NeuralNERLoadError(NeuralNERError):
    """Raised when a self-hosted neural checkpoint cannot be loaded."""


@dataclass(frozen=True)
class NeuralNERConfig:
    """Configuration for local sliding-window token classification."""

    model_path: str | Path = DEFAULT_NEURAL_MODEL_PATH
    device: str | None = None
    max_length: int = 512
    stride: int = 128
    batch_size: int = 8
    confidence_threshold: float = 0.0
    confidence_thresholds: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_length < 3:
            raise ValueError("max_length must be at least 3")
        if self.stride < 0 or self.stride >= self.max_length:
            raise ValueError("stride must be non-negative and smaller than max_length")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")
        normalized_thresholds: dict[str, float] = {}
        for entity_type, raw_threshold in self.confidence_thresholds.items():
            if entity_type not in OFFICIAL_ENTITY_TYPES:
                raise ValueError(
                    "confidence_thresholds contains unsupported entity type: "
                    f"{entity_type}"
                )
            if isinstance(raw_threshold, bool) or not isinstance(
                raw_threshold, (int, float)
            ):
                raise ValueError(
                    f"confidence_thresholds[{entity_type!r}] must be numeric"
                )
            threshold = float(raw_threshold)
            if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
                raise ValueError(
                    f"confidence_thresholds[{entity_type!r}] must be in [0, 1]"
                )
            normalized_thresholds[entity_type] = threshold
        object.__setattr__(self, "confidence_thresholds", normalized_thresholds)


@dataclass(frozen=True)
class DecodedSpan:
    """One decoded raw-text span before conversion to the official schema."""

    start: int
    end: int
    entity_type: str
    confidence: float = 1.0

    @property
    def length(self) -> int:
        return self.end - self.start


def align_entities_to_bio_labels(
    offset_mapping: Sequence[Sequence[int]],
    entities: Sequence[Mapping[str, Any]],
    *,
    ignore_index: int = -100,
    label_to_id: Mapping[str, int] = LABEL_TO_ID,
) -> list[int]:
    """Align raw character spans to one fast-tokenizer offset window.

    Special and padding tokens conventionally carry ``(0, 0)`` offsets and
    receive ``ignore_index``.  A token that overlaps a gold span is labeled
    from that span.  When an overflow window starts inside an entity, its first
    visible token remains ``I-*`` because the raw entity began earlier.
    """

    normalized_entities = _normalized_gold_entities(entities)
    outside_id = _required_label_id(OUTSIDE_LABEL, label_to_id)
    aligned: list[int] = []

    for raw_offset in offset_mapping:
        token_start, token_end = _offset_pair(raw_offset)
        if token_end <= token_start:
            aligned.append(ignore_index)
            continue

        matches = [
            entity
            for entity in normalized_entities
            if token_start < entity[1] and entity[0] < token_end
        ]
        if not matches:
            aligned.append(outside_id)
            continue
        if len(matches) > 1:
            raise ValueError(
                "one token overlaps multiple gold entities; BIO alignment is ambiguous"
            )

        entity_start, _, entity_type = matches[0]
        prefix = "B" if token_start <= entity_start < token_end else "I"
        aligned.append(_required_label_id(f"{prefix}-{entity_type}", label_to_id))

    return aligned


def decode_bio_spans(
    offset_mapping: Sequence[Sequence[int]],
    labels: Sequence[int | str],
    *,
    scores: Sequence[float] | None = None,
    id_to_label: Mapping[int, str] = ID_TO_LABEL,
    confidence_threshold: float = 0.0,
) -> list[DecodedSpan]:
    """Decode one BIO window into raw spans with deterministic recovery.

    A malformed ``I-X`` without a matching open span is treated as ``B-X``.
    This makes chunk boundaries and imperfect model transitions recoverable
    without ever changing the tokenizer's raw offsets.
    """

    if len(offset_mapping) != len(labels):
        raise ValueError("offset_mapping and labels must have equal length")
    if scores is not None and len(scores) != len(labels):
        raise ValueError("scores and labels must have equal length")
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be in [0, 1]")

    token_scores = [1.0] * len(labels) if scores is None else [float(value) for value in scores]
    decoded: list[DecodedSpan] = []
    current_start: int | None = None
    current_end: int | None = None
    current_type: str | None = None
    current_scores: list[float] = []

    def flush() -> None:
        nonlocal current_start, current_end, current_type, current_scores
        if current_start is not None and current_end is not None and current_type is not None:
            confidence = sum(current_scores) / len(current_scores)
            if confidence >= confidence_threshold and current_end > current_start:
                decoded.append(
                    DecodedSpan(
                        start=current_start,
                        end=current_end,
                        entity_type=current_type,
                        confidence=confidence,
                    )
                )
        current_start = None
        current_end = None
        current_type = None
        current_scores = []

    for raw_offset, raw_label, token_score in zip(
        offset_mapping,
        labels,
        token_scores,
    ):
        token_start, token_end = _offset_pair(raw_offset)
        if token_end <= token_start:
            flush()
            continue

        label = _label_name(raw_label, id_to_label)
        if label == OUTSIDE_LABEL:
            flush()
            continue
        prefix, entity_type = _split_bio_label(label)

        if prefix == "B" or current_type != entity_type:
            flush()
            current_start = token_start
            current_end = token_end
            current_type = entity_type
            current_scores = [token_score]
            continue

        # Matching I-* continuation.  Gaps are intentional: the raw slice must
        # include whitespace/punctuation between subword tokens.
        current_end = max(current_end if current_end is not None else token_end, token_end)
        current_scores.append(token_score)

    flush()
    return decoded


def merge_sliding_window_spans(spans: Sequence[DecodedSpan]) -> list[DecodedSpan]:
    """Deduplicate window predictions and resolve overlaps deterministically."""

    by_type: dict[str, list[DecodedSpan]] = {
        entity_type: [] for entity_type in OFFICIAL_ENTITY_TYPES
    }
    for span in spans:
        if span.entity_type not in by_type:
            raise ValueError(f"unsupported entity type: {span.entity_type}")
        if span.start < 0 or span.end <= span.start:
            raise ValueError("decoded spans must use non-empty non-negative offsets")
        by_type[span.entity_type].append(span)

    consolidated: list[DecodedSpan] = []
    for entity_type in OFFICIAL_ENTITY_TYPES:
        ordered = sorted(
            by_type[entity_type],
            key=lambda span: (span.start, span.end, -span.confidence),
        )
        for span in ordered:
            if not consolidated or consolidated[-1].entity_type != entity_type:
                consolidated.append(span)
                continue
            previous = consolidated[-1]
            if span.start >= previous.end:
                consolidated.append(span)
                continue
            consolidated[-1] = DecodedSpan(
                start=min(previous.start, span.start),
                end=max(previous.end, span.end),
                entity_type=entity_type,
                confidence=max(previous.confidence, span.confidence),
            )

    type_priority = {entity_type: index for index, entity_type in enumerate(OFFICIAL_ENTITY_TYPES)}
    selected: list[DecodedSpan] = []
    for span in sorted(
        consolidated,
        key=lambda item: (
            -item.confidence,
            -item.length,
            type_priority[item.entity_type],
            item.start,
            item.end,
        ),
    ):
        if any(_spans_overlap(span, existing) for existing in selected):
            continue
        selected.append(span)
    return sorted(
        selected,
        key=lambda item: (item.start, item.end, type_priority[item.entity_type]),
    )


def decoded_spans_to_entities(
    text: str,
    spans: Sequence[DecodedSpan],
) -> list[dict[str, Any]]:
    """Convert decoded spans to validated official entities using raw slices."""

    entities: list[dict[str, Any]] = []
    for span in spans:
        if span.end > len(text):
            raise ValueError(
                f"decoded span [{span.start}, {span.end}] exceeds raw text length {len(text)}"
            )
        entities.append(
            {
                "text": text[span.start : span.end],
                "position": [span.start, span.end],
                "type": span.entity_type,
                "assertions": [],
                "candidates": [],
            }
        )
    validate_file_payload(entities, raw_text=text)
    return entities


class NeuralEntityExtractor:
    """Strict local neural extractor; it never falls back to rule predictions."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_NEURAL_MODEL_PATH,
        *,
        config: NeuralNERConfig | None = None,
        tokenizer: Any | None = None,
        model: Any | None = None,
        torch_module: Any | None = None,
    ):
        if (tokenizer is None) != (model is None):
            raise ValueError("tokenizer and model must be supplied together")
        self.config = config or NeuralNERConfig(model_path=model_path)
        self._tokenizer = tokenizer
        self._model = model
        self._torch = torch_module
        self._prepared = False

    @property
    def model_path(self) -> Path:
        return Path(self.config.model_path)

    @property
    def device(self) -> str:
        return self.config.device or _default_device(self._torch)

    def extract(self, text: str) -> list[dict[str, Any]]:
        """Predict entities for one raw note with overlapping token windows."""

        if not isinstance(text, str):
            raise TypeError("text must be a string")
        tokenizer, model = self._ensure_components()
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=self.config.max_length,
            stride=self.config.stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt",
        )
        if "offset_mapping" not in encoded:
            raise NeuralNERError("fast tokenizer did not return offset_mapping")

        offset_windows = _offset_windows(encoded["offset_mapping"])
        model_inputs = {
            key: value
            for key, value in encoded.items()
            if key not in {"offset_mapping", "overflow_to_sample_mapping"}
        }

        all_spans: list[DecodedSpan] = []
        for batch_start in range(0, len(offset_windows), self.config.batch_size):
            batch_end = min(batch_start + self.config.batch_size, len(offset_windows))
            batch_inputs = {
                key: _move_to_device(_slice_batch(value, batch_start, batch_end), self.device)
                for key, value in model_inputs.items()
            }
            with _inference_context(self._torch):
                output = model(**batch_inputs)
            logits = output["logits"] if isinstance(output, Mapping) else output.logits
            logit_windows = _logit_windows(logits)
            expected_windows = batch_end - batch_start
            if len(logit_windows) != expected_windows:
                raise NeuralNERError(
                    f"model returned {len(logit_windows)} windows for batch of {expected_windows}"
                )

            for window_index, window_logits in enumerate(logit_windows):
                offsets = offset_windows[batch_start + window_index]
                if len(window_logits) != len(offsets):
                    raise NeuralNERError(
                        "model token count does not match tokenizer offset count"
                    )
                label_ids, probabilities = _argmax_probabilities(window_logits)
                all_spans.extend(
                    decode_bio_spans(
                        offsets,
                        label_ids,
                        scores=probabilities,
                        # Per-type thresholds are applied to individual window
                        # spans below, before overlap consolidation.  Keeping
                        # decoding lossless here prevents an unrelated global
                        # threshold from masking a calibrated type override.
                        confidence_threshold=(
                            0.0
                            if self.config.confidence_thresholds
                            else self.config.confidence_threshold
                        ),
                    )
                )

        if self.config.confidence_thresholds:
            all_spans = [
                span
                for span in all_spans
                if span.confidence
                >= self.config.confidence_thresholds.get(
                    span.entity_type,
                    self.config.confidence_threshold,
                )
            ]
        merged = merge_sliding_window_spans(all_spans)
        return decoded_spans_to_entities(text, merged)

    def _ensure_components(self) -> tuple[Any, Any]:
        if self._tokenizer is None or self._model is None:
            try:
                self._tokenizer, self._model, loaded_torch = load_local_ner_components(
                    self.model_path
                )
            except Exception as exc:  # noqa: BLE001 - converted to a stable strict load error.
                raise NeuralNERLoadError(
                    f"cannot load local neural NER checkpoint at {self.model_path}: {exc}"
                ) from exc
            if self._torch is None:
                self._torch = loaded_torch

        if getattr(self._tokenizer, "is_fast", True) is not True:
            raise NeuralNERLoadError(
                "neural NER requires a fast tokenizer with raw offset mappings"
            )
        if not self._prepared:
            if hasattr(self._model, "to"):
                self._model.to(self.device)
            if hasattr(self._model, "eval"):
                self._model.eval()
            model_config = getattr(self._model, "config", None)
            num_labels = getattr(model_config, "num_labels", len(BIO_LABELS))
            if num_labels != len(BIO_LABELS):
                raise NeuralNERLoadError(
                    f"checkpoint has {num_labels} labels; expected {len(BIO_LABELS)}"
                )
            configured_id_to_label = getattr(model_config, "id2label", None)
            if isinstance(configured_id_to_label, Mapping) and configured_id_to_label:
                try:
                    normalized_id_to_label = {
                        int(label_id): str(label)
                        for label_id, label in configured_id_to_label.items()
                    }
                except (TypeError, ValueError) as exc:
                    raise NeuralNERLoadError(
                        "checkpoint id2label keys must be integer label ids"
                    ) from exc
                if normalized_id_to_label != ID_TO_LABEL:
                    raise NeuralNERLoadError(
                        "checkpoint id2label mapping does not match the official BIO label order"
                    )
            self._prepared = True
        return self._tokenizer, self._model


def build_neural_extractor(
    model_path: str | Path = DEFAULT_NEURAL_MODEL_PATH,
    *,
    device: str | None = None,
    max_length: int = 512,
    stride: int = 128,
    batch_size: int = 8,
    confidence_threshold: float = 0.0,
    confidence_thresholds: Mapping[str, float] | None = None,
) -> NeuralEntityExtractor:
    """Build a strict, lazily loaded extractor from a self-hosted checkpoint."""

    return NeuralEntityExtractor(
        config=NeuralNERConfig(
            model_path=model_path,
            device=device,
            max_length=max_length,
            stride=stride,
            batch_size=batch_size,
            confidence_threshold=confidence_threshold,
            confidence_thresholds=confidence_thresholds or {},
        )
    )


def load_local_ner_components(model_path: str | Path) -> tuple[Any, Any, Any]:
    """Load tokenizer/model locally; network fallback is deliberately disabled."""

    try:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
    except ImportError as exc:
        raise NeuralNERLoadError(
            "PyTorch and Transformers are required to load a neural NER checkpoint"
        ) from exc

    local_path = str(model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        local_path,
        use_fast=True,
        local_files_only=True,
        # Transformers 4.57 can falsely classify large non-Mistral vocabularies
        # when model and tokenizer files share a local directory.
        fix_mistral_regex=False,
    )
    model = AutoModelForTokenClassification.from_pretrained(
        local_path,
        local_files_only=True,
    )
    return tokenizer, model, torch


def _normalized_gold_entities(
    entities: Sequence[Mapping[str, Any]],
) -> list[tuple[int, int, str]]:
    normalized: list[tuple[int, int, str]] = []
    for entity in entities:
        position = entity.get("position")
        if not isinstance(position, Sequence) or isinstance(position, (str, bytes)):
            raise ValueError("entity position must contain [start, end]")
        if len(position) != 2:
            raise ValueError("entity position must contain [start, end]")
        start, end = position
        if isinstance(start, bool) or isinstance(end, bool):
            raise ValueError("entity offsets must be integers")
        if not isinstance(start, int) or not isinstance(end, int):
            raise ValueError("entity offsets must be integers")
        entity_type = str(entity.get("type", ""))
        if entity_type not in OFFICIAL_ENTITY_TYPES:
            raise ValueError(f"unsupported entity type: {entity_type}")
        if start < 0 or end <= start:
            raise ValueError("gold entity spans must be non-empty and non-negative")
        normalized.append((start, end, entity_type))

    normalized.sort(key=lambda item: (item[0], item[1], item[2]))
    for left, right in zip(normalized, normalized[1:]):
        if left[1] > right[0]:
            raise ValueError("overlapping gold entities cannot be BIO-aligned")
    return normalized


def _required_label_id(label: str, label_to_id: Mapping[str, int]) -> int:
    try:
        return int(label_to_id[label])
    except KeyError as exc:
        raise ValueError(f"label mapping is missing {label}") from exc


def _offset_pair(raw_offset: Sequence[int]) -> tuple[int, int]:
    if len(raw_offset) != 2:
        raise ValueError("each tokenizer offset must contain [start, end]")
    return int(raw_offset[0]), int(raw_offset[1])


def _label_name(raw_label: int | str, id_to_label: Mapping[int, str]) -> str:
    if isinstance(raw_label, str):
        label = raw_label
    else:
        try:
            label = id_to_label[int(raw_label)]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"unknown BIO label id: {raw_label}") from exc
    if label == OUTSIDE_LABEL:
        return label
    _split_bio_label(label)
    return label


def _split_bio_label(label: str) -> tuple[str, str]:
    if "-" not in label:
        raise ValueError(f"invalid BIO label: {label}")
    prefix, entity_type = label.split("-", 1)
    if prefix not in {"B", "I"} or entity_type not in OFFICIAL_ENTITY_TYPES:
        raise ValueError(f"invalid BIO label: {label}")
    return prefix, entity_type


def _spans_overlap(left: DecodedSpan, right: DecodedSpan) -> bool:
    return left.start < right.end and right.start < left.end


def _to_python(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _offset_windows(value: Any) -> list[list[tuple[int, int]]]:
    raw = _to_python(value)
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise NeuralNERError("offset_mapping must be a sequence")
    if not raw:
        return []
    first = raw[0]
    if _looks_like_offset(first):
        raw = [raw]
    windows: list[list[tuple[int, int]]] = []
    for window in raw:
        windows.append([_offset_pair(offset) for offset in window])
    return windows


def _looks_like_offset(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) == 2
        and all(isinstance(item, (int, float)) for item in value)
    )


def _logit_windows(value: Any) -> list[list[list[float]]]:
    raw = _to_python(value)
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise NeuralNERError("model logits must be a sequence")
    if not raw:
        return []
    # A direct fake may return [tokens, labels] for a single window.
    first = raw[0]
    if first and isinstance(first, Sequence) and isinstance(first[0], (int, float)):
        raw = [raw]
    return [
        [[float(score) for score in token_scores] for token_scores in window]
        for window in raw
    ]


def _argmax_probabilities(
    window_logits: Sequence[Sequence[float]],
) -> tuple[list[int], list[float]]:
    labels: list[int] = []
    probabilities: list[float] = []
    for token_logits in window_logits:
        if len(token_logits) != len(BIO_LABELS):
            raise NeuralNERError(
                f"model emitted {len(token_logits)} labels; expected {len(BIO_LABELS)}"
            )
        best_index = max(range(len(token_logits)), key=lambda index: token_logits[index])
        maximum = token_logits[best_index]
        denominator = sum(math.exp(value - maximum) for value in token_logits)
        labels.append(best_index)
        probabilities.append(1.0 / denominator)
    return labels, probabilities


def _slice_batch(value: Any, start: int, end: int) -> Any:
    try:
        return value[start:end]
    except TypeError as exc:
        raise NeuralNERError("tokenizer model inputs must support batch slicing") from exc


def _move_to_device(value: Any, device: str) -> Any:
    if hasattr(value, "to"):
        return value.to(device)
    return value


def _default_device(torch_module: Any | None) -> str:
    if torch_module is not None:
        cuda = getattr(torch_module, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "is_available", None)):
            return "cuda" if cuda.is_available() else "cpu"
    return "cpu"


def _inference_context(torch_module: Any | None) -> ContextManager[Any]:
    if torch_module is not None:
        inference_mode = getattr(torch_module, "inference_mode", None)
        if callable(inference_mode):
            return inference_mode()
        no_grad = getattr(torch_module, "no_grad", None)
        if callable(no_grad):
            return no_grad()
    return nullcontext()
