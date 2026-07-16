"""Deterministic local token-classification fine-tuning for clinical NER."""

from __future__ import annotations

import inspect
import json
import os
import random
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from clinical_nlp.validation.official_schema import (
    OFFICIAL_ENTITY_TYPES,
    ValidationError,
    validate_file_payload,
)


IGNORE_LABEL_ID = -100
BIO_LABELS = (
    "O",
    *(
        label
        for entity_type in OFFICIAL_ENTITY_TYPES
        for label in (f"B-{entity_type}", f"I-{entity_type}")
    ),
)
LABEL_TO_ID = {label: index for index, label in enumerate(BIO_LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}
TRAIN_SPLITS = ("seed", "silver")
MAX_PARAMETERS = 9_000_000_000


class NerTrainingDataError(ValueError):
    """Raised when NER data or configuration cannot support safe training."""


class NerDependencyError(RuntimeError):
    """Raised when the local neural-training dependencies are unavailable."""


@dataclass(frozen=True)
class NerTrainingConfig:
    """Validated configuration for one local NER fine-tuning run."""

    name: str
    data_root: str
    input_paths: tuple[str, ...]
    train_splits: tuple[str, ...]
    eval_split: str | None
    base_model: str
    output_dir: str
    report_path: str
    max_length: int
    stride: int
    learning_rate: float
    num_train_epochs: float
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    weight_decay: float
    warmup_ratio: float
    seed: int
    device: str
    fp16: bool
    local_files_only: bool
    save_total_limit: int
    dataloader_num_workers: int
    gradient_checkpointing: bool


class EncodedNerDataset(Sequence[Mapping[str, Sequence[int]]]):
    """Minimal Trainer-compatible dataset without a datasets dependency."""

    def __init__(self, examples: Sequence[Mapping[str, Sequence[int]]]):
        self._examples = tuple(dict(example) for example in examples)

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> Mapping[str, Sequence[int]]:
        return self._examples[index]


def load_ner_training_config(
    path: str | Path = "data/training/configs/ner_training.json",
) -> NerTrainingConfig:
    """Load and validate the committed local NER training configuration."""

    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8-sig") as handle:
            raw = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise NerTrainingDataError(f"cannot load NER training config {config_path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise NerTrainingDataError("NER training config must be a JSON object")

    if raw.get("purpose") != "training" or raw.get("uses_labels") is not True:
        raise NerTrainingDataError(
            "NER training config must declare purpose=training and uses_labels=true"
        )
    if raw.get("official_test_usage") != "forbidden":
        raise NerTrainingDataError("official test usage must be forbidden for NER training")

    train_splits = _string_tuple(raw, "train_splits")
    if train_splits != TRAIN_SPLITS:
        raise NerTrainingDataError(
            f"NER fine-tuning must use exactly {list(TRAIN_SPLITS)}, got {list(train_splits)}"
        )
    input_paths = _string_tuple(raw, "input_paths")
    expected_suffixes = tuple(f"splits/{split}.jsonl" for split in TRAIN_SPLITS)
    observed_suffixes = tuple(path.replace("\\", "/") for path in input_paths)
    if len(observed_suffixes) != len(expected_suffixes) or any(
        not observed.endswith(expected)
        for observed, expected in zip(observed_suffixes, expected_suffixes)
    ):
        raise NerTrainingDataError(
            "NER training input_paths must contain seed.jsonl and silver.jsonl only"
        )

    eval_split_value = raw.get("eval_split")
    if eval_split_value is not None and not isinstance(eval_split_value, str):
        raise NerTrainingDataError("eval_split must be a string or null")
    if eval_split_value in train_splits:
        raise NerTrainingDataError("eval_split must not be one of the training splits")

    device = _required_string(raw, "device")
    if device not in {"auto", "cpu", "cuda"}:
        raise NerTrainingDataError("device must be one of: auto, cpu, cuda")

    max_length = _positive_int(raw, "max_length")
    stride = _non_negative_int(raw, "stride")
    if stride >= max_length:
        raise NerTrainingDataError("stride must be smaller than max_length")

    return NerTrainingConfig(
        name=_required_string(raw, "name"),
        data_root=_required_string(raw, "data_root"),
        input_paths=input_paths,
        train_splits=train_splits,
        eval_split=eval_split_value,
        base_model=_required_string(raw, "base_model"),
        output_dir=_required_string(raw, "output_dir"),
        report_path=_required_string(raw, "report_path"),
        max_length=max_length,
        stride=stride,
        learning_rate=_positive_number(raw, "learning_rate"),
        num_train_epochs=_positive_number(raw, "num_train_epochs"),
        per_device_train_batch_size=_positive_int(raw, "per_device_train_batch_size"),
        per_device_eval_batch_size=_positive_int(raw, "per_device_eval_batch_size"),
        gradient_accumulation_steps=_positive_int(raw, "gradient_accumulation_steps"),
        weight_decay=_bounded_number(raw, "weight_decay", minimum=0.0, maximum=1.0),
        warmup_ratio=_bounded_number(raw, "warmup_ratio", minimum=0.0, maximum=1.0),
        seed=_non_negative_int(raw, "seed"),
        device=device,
        fp16=_required_bool(raw, "fp16"),
        local_files_only=_required_bool(raw, "local_files_only"),
        save_total_limit=_positive_int(raw, "save_total_limit"),
        dataloader_num_workers=_non_negative_int(raw, "dataloader_num_workers"),
        gradient_checkpointing=_required_bool(raw, "gradient_checkpointing"),
    )


def load_ner_records(
    root: str | Path = "data/training",
    *,
    splits: tuple[str, ...] = TRAIN_SPLITS,
) -> list[Mapping[str, Any]]:
    """Load embedded raw text and span labels from manifest-declared splits."""

    root_path = Path(root)
    manifest_path = root_path / "manifest.json"
    try:
        with manifest_path.open("r", encoding="utf-8-sig") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise NerTrainingDataError(f"cannot load training manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, Mapping):
        raise NerTrainingDataError("training manifest must be a JSON object")

    split_registry = manifest.get("splits")
    if not isinstance(split_registry, Mapping):
        raise NerTrainingDataError("training manifest must contain a splits object")

    records: list[Mapping[str, Any]] = []
    seen_ids: set[str] = set()
    for split in splits:
        split_info = split_registry.get(split)
        if not isinstance(split_info, Mapping) or not isinstance(split_info.get("path"), str):
            raise NerTrainingDataError(f"training manifest has no valid path for split {split}")
        split_path = root_path / str(split_info["path"])
        for line_number, record in _read_jsonl(split_path):
            record_id = str(record.get("id", ""))
            if not record_id:
                raise NerTrainingDataError(f"{split_path}:{line_number}: record id is required")
            if record_id in seen_ids:
                raise NerTrainingDataError(f"duplicate NER record id: {record_id}")
            if record.get("split") != split:
                raise NerTrainingDataError(
                    f"{split_path}:{line_number}: split field must be {split}"
                )
            text = record.get("text")
            entities = record.get("entities")
            if not isinstance(text, str) or not isinstance(entities, list):
                raise NerTrainingDataError(
                    f"{split_path}:{line_number}: text must be a string and entities a list"
                )
            try:
                validate_file_payload(
                    entities,
                    raw_text=text,
                    path=f"{split_path}:{line_number}.entities",
                )
            except ValidationError as exc:
                raise NerTrainingDataError(str(exc)) from exc
            seen_ids.add(record_id)
            records.append(record)
    return records


def entity_type_distribution(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Return stable counts for every official entity type."""

    counts: Counter[str] = Counter()
    for record in records:
        entities = record.get("entities", [])
        if isinstance(entities, Sequence) and not isinstance(entities, (str, bytes)):
            for entity in entities:
                if isinstance(entity, Mapping):
                    counts[str(entity.get("type", ""))] += 1
    return {entity_type: counts[entity_type] for entity_type in OFFICIAL_ENTITY_TYPES}


def require_all_entity_types(
    records: Sequence[Mapping[str, Any]],
    *,
    context: str = "seed+silver NER training data",
) -> dict[str, int]:
    """Fail before model loading when any official training class is absent."""

    distribution = entity_type_distribution(records)
    missing = [entity_type for entity_type, count in distribution.items() if count == 0]
    if missing:
        raise NerTrainingDataError(
            f"{context} missing official entity type coverage: {missing}; "
            f"distribution={distribution}"
        )
    return distribution


def align_char_spans_to_bio(
    offset_mapping: Sequence[Sequence[int]],
    entities: Sequence[Mapping[str, Any]],
    *,
    special_tokens_mask: Sequence[int] | None = None,
) -> list[int]:
    """Align raw end-exclusive character spans to BIO token labels."""

    labels, aligned = _align_offsets(
        offset_mapping,
        entities,
        special_tokens_mask=special_tokens_mask,
        require_all_entities=True,
        ignore_partial_entities=False,
    )
    if len(aligned) != len(entities):
        raise NerTrainingDataError("not all entities were aligned to tokenizer offsets")
    return labels


def tokenize_ner_records(
    tokenizer: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    max_length: int,
    stride: int,
) -> list[dict[str, list[int]]]:
    """Tokenize records with overflow windows while retaining raw span labels."""

    if not getattr(tokenizer, "is_fast", False):
        raise NerTrainingDataError(
            "NER training requires a fast tokenizer with return_offsets_mapping support"
        )
    if max_length <= 0 or stride < 0 or stride >= max_length:
        raise NerTrainingDataError("max_length must be positive and 0 <= stride < max_length")

    examples: list[dict[str, list[int]]] = []
    for record in records:
        text = record.get("text")
        entities = record.get("entities")
        record_id = str(record.get("id", "<unknown>"))
        if not isinstance(text, str) or not isinstance(entities, list):
            raise NerTrainingDataError(f"record {record_id} has invalid text/entities")
        try:
            validate_file_payload(entities, raw_text=text, path=f"{record_id}.entities")
        except ValidationError as exc:
            raise NerTrainingDataError(str(exc)) from exc
        if not text:
            continue

        try:
            encoded = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                stride=stride,
                return_offsets_mapping=True,
                return_special_tokens_mask=True,
                return_overflowing_tokens=True,
                padding=False,
            )
        except (NotImplementedError, TypeError, ValueError) as exc:
            raise NerTrainingDataError(
                f"tokenizer cannot produce raw offsets for record {record_id}: {exc}"
            ) from exc

        offset_batches = _as_offset_batches(encoded.get("offset_mapping"), record_id)
        special_batches = _as_integer_batches(
            encoded.get("special_tokens_mask"),
            "special_tokens_mask",
            record_id,
        )
        input_batches = _as_integer_batches(encoded.get("input_ids"), "input_ids", record_id)
        attention_batches = _as_integer_batches(
            encoded.get("attention_mask"),
            "attention_mask",
            record_id,
        )
        token_type_value = encoded.get("token_type_ids")
        token_type_batches = (
            _as_integer_batches(token_type_value, "token_type_ids", record_id)
            if token_type_value is not None
            else None
        )

        batch_count = len(offset_batches)
        if not all(len(batches) == batch_count for batches in (
            special_batches,
            input_batches,
            attention_batches,
        )):
            raise NerTrainingDataError(f"tokenizer returned inconsistent window counts for {record_id}")
        if token_type_batches is not None and len(token_type_batches) != batch_count:
            raise NerTrainingDataError(f"tokenizer returned inconsistent token_type_ids for {record_id}")

        aligned_entities: set[int] = set()
        for chunk_index in range(batch_count):
            labels, aligned = _align_offsets(
                offset_batches[chunk_index],
                entities,
                special_tokens_mask=special_batches[chunk_index],
                require_all_entities=False,
                ignore_partial_entities=True,
            )
            aligned_entities.update(aligned)
            example = {
                "input_ids": input_batches[chunk_index],
                "attention_mask": attention_batches[chunk_index],
                "labels": labels,
            }
            if token_type_batches is not None:
                example["token_type_ids"] = token_type_batches[chunk_index]
            examples.append(example)

        missing = sorted(set(range(len(entities))) - aligned_entities)
        if missing:
            raise NerTrainingDataError(
                f"record {record_id} has entity spans not fully represented by tokenizer windows: {missing}"
            )
    if not examples:
        raise NerTrainingDataError("tokenization produced no non-empty NER examples")
    return examples


def validate_ner_training_readiness(config: NerTrainingConfig) -> dict[str, Any]:
    """Validate data coverage and leakage policy without loading a neural model."""

    train_records, eval_records, distribution, leakage_report = _prepare_ner_data(config)
    return {
        "passed": True,
        "data_root": config.data_root,
        "train_splits": list(config.train_splits),
        "eval_split": config.eval_split,
        "train_record_count": len(train_records),
        "eval_record_count": len(eval_records),
        "train_entity_type_distribution": distribution,
        "leakage_guard": leakage_report,
        "official_test_usage": "forbidden",
    }


def train_ner(config: NerTrainingConfig) -> dict[str, Any]:
    """Fine-tune and save a local Hugging Face token-classification checkpoint."""

    train_records, eval_records, train_distribution, _ = _prepare_ner_data(config)

    try:
        import torch
        from transformers import (
            AutoModelForTokenClassification,
            AutoTokenizer,
            DataCollatorForTokenClassification,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as exc:
        raise NerDependencyError(
            "local NER training requires torch, transformers, and accelerate"
        ) from exc

    _set_deterministic_seed(torch, set_seed, config.seed)
    device = _resolve_device(torch, config.device)
    if config.fp16 and device != "cuda":
        raise NerTrainingDataError("fp16 training requires a CUDA device")

    tokenizer = AutoTokenizer.from_pretrained(
        config.base_model,
        use_fast=True,
        local_files_only=config.local_files_only,
        fix_mistral_regex=False,
    )
    if not getattr(tokenizer, "is_fast", False):
        raise NerTrainingDataError(
            "configured base model has no fast tokenizer; raw offset alignment is required"
        )

    train_examples = tokenize_ner_records(
        tokenizer,
        train_records,
        max_length=config.max_length,
        stride=config.stride,
    )
    eval_examples = (
        tokenize_ner_records(
            tokenizer,
            eval_records,
            max_length=config.max_length,
            stride=config.stride,
        )
        if any(str(record.get("text", "")) for record in eval_records)
        else []
    )

    model = AutoModelForTokenClassification.from_pretrained(
        config.base_model,
        num_labels=len(BIO_LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
        local_files_only=config.local_files_only,
        ignore_mismatched_sizes=True,
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count > MAX_PARAMETERS:
        raise NerTrainingDataError(
            f"model has {parameter_count} parameters, exceeding the {MAX_PARAMETERS} limit"
        )
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    output_dir = Path(config.output_dir)
    has_eval = bool(eval_examples)
    arguments = _build_training_arguments(
        TrainingArguments,
        config,
        output_dir=output_dir,
        use_cuda=device == "cuda",
        has_eval=has_eval,
    )
    collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        pad_to_multiple_of=8 if config.fp16 else None,
        label_pad_token_id=IGNORE_LABEL_ID,
    )
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": arguments,
        "train_dataset": EncodedNerDataset(train_examples),
        "eval_dataset": EncodedNerDataset(eval_examples) if has_eval else None,
        "data_collator": collator,
    }
    trainer_parameters = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**trainer_kwargs)

    train_result = trainer.train()
    eval_metrics = trainer.evaluate() if has_eval else {}
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    report = {
        "schema_version": "clinical-nlp-ner-training-v1",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "name": config.name,
        "model": {
            "base_model": config.base_model,
            "checkpoint_path": str(output_dir),
            "parameter_count": parameter_count,
            "local_files_only": config.local_files_only,
            "uses_external_api": False,
        },
        "data": {
            "root": config.data_root,
            "train_splits": list(config.train_splits),
            "eval_split": config.eval_split,
            "train_record_count": len(train_records),
            "eval_record_count": len(eval_records),
            "train_window_count": len(train_examples),
            "eval_window_count": len(eval_examples),
            "train_entity_type_distribution": train_distribution,
        },
        "labels": {
            "scheme": "BIO",
            "ignore_label_id": IGNORE_LABEL_ID,
            "label_to_id": LABEL_TO_ID,
        },
        "reproducibility": {
            "seed": config.seed,
            "deterministic_algorithms": True,
            "official_test_usage": "forbidden",
        },
        "hardware": _hardware_report(torch, device, config.fp16),
        "hyperparameters": {
            "max_length": config.max_length,
            "stride": config.stride,
            "learning_rate": config.learning_rate,
            "num_train_epochs": config.num_train_epochs,
            "per_device_train_batch_size": config.per_device_train_batch_size,
            "per_device_eval_batch_size": config.per_device_eval_batch_size,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            "weight_decay": config.weight_decay,
            "warmup_ratio": config.warmup_ratio,
            "gradient_checkpointing": config.gradient_checkpointing,
        },
        "train_metrics": _json_ready(train_result.metrics),
        "eval_metrics": _json_ready(eval_metrics),
    }
    report_path = Path(config.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def _prepare_ner_data(
    config: NerTrainingConfig,
) -> tuple[
    list[Mapping[str, Any]],
    list[Mapping[str, Any]],
    dict[str, int],
    dict[str, Any],
]:
    from clinical_nlp.data import check_test_set_leakage, validate_training_data

    if config.train_splits != TRAIN_SPLITS:
        raise NerTrainingDataError(
            f"training splits must be exactly {list(TRAIN_SPLITS)}"
        )
    validate_training_data(config.data_root)
    leakage_report = check_test_set_leakage(config.data_root, scope="training")
    if not leakage_report.passed:
        raise NerTrainingDataError(
            f"test-set leakage guard blocked NER training: {leakage_report.to_dict()}"
        )

    train_records = load_ner_records(config.data_root, splits=config.train_splits)
    distribution = require_all_entity_types(train_records)
    eval_records = (
        load_ner_records(config.data_root, splits=(config.eval_split,))
        if config.eval_split
        else []
    )
    return train_records, eval_records, distribution, leakage_report.to_dict()


def _align_offsets(
    offset_mapping: Sequence[Sequence[int]],
    entities: Sequence[Mapping[str, Any]],
    *,
    special_tokens_mask: Sequence[int] | None,
    require_all_entities: bool,
    ignore_partial_entities: bool,
) -> tuple[list[int], set[int]]:
    offsets = _normalise_offsets(offset_mapping)
    if special_tokens_mask is None:
        mask = [1 if start == end else 0 for start, end in offsets]
    else:
        if len(special_tokens_mask) != len(offsets):
            raise NerTrainingDataError("special_tokens_mask length does not match offsets")
        mask = [int(value) for value in special_tokens_mask]
    spans = _normalise_entity_spans(entities)

    labels = [
        IGNORE_LABEL_ID if mask[index] or start == end else LABEL_TO_ID["O"]
        for index, (start, end) in enumerate(offsets)
    ]
    aligned: set[int] = set()
    for entity_index, (entity_start, entity_end, entity_type) in enumerate(spans):
        token_indices = [
            index
            for index, (token_start, token_end) in enumerate(offsets)
            if not mask[index]
            and token_end > token_start
            and token_start < entity_end
            and entity_start < token_end
        ]
        if not token_indices:
            if require_all_entities:
                raise NerTrainingDataError(
                    f"entity span [{entity_start}, {entity_end}] has no tokenizer offsets"
                )
            continue

        first_start = offsets[token_indices[0]][0]
        last_end = offsets[token_indices[-1]][1]
        is_complete = first_start == entity_start and last_end == entity_end
        if not is_complete:
            if ignore_partial_entities:
                for token_index in token_indices:
                    labels[token_index] = IGNORE_LABEL_ID
                continue
            raise NerTrainingDataError(
                "entity boundary is not representable by tokenizer offsets: "
                f"entity=[{entity_start}, {entity_end}], tokens=[{first_start}, {last_end}]"
            )

        for relative_index, token_index in enumerate(token_indices):
            prefix = "B" if relative_index == 0 else "I"
            labels[token_index] = LABEL_TO_ID[f"{prefix}-{entity_type}"]
        aligned.add(entity_index)

    if require_all_entities and len(aligned) != len(spans):
        raise NerTrainingDataError("not all entities were aligned")
    return labels, aligned


def _normalise_offsets(offset_mapping: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
    offsets: list[tuple[int, int]] = []
    for index, offset in enumerate(offset_mapping):
        if not isinstance(offset, Sequence) or isinstance(offset, (str, bytes)) or len(offset) != 2:
            raise NerTrainingDataError(f"offset_mapping[{index}] must contain [start, end]")
        start, end = offset
        if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
            raise NerTrainingDataError(f"offset_mapping[{index}] values must be integers")
        if start < 0 or end < start:
            raise NerTrainingDataError(f"offset_mapping[{index}] is invalid: {offset}")
        offsets.append((start, end))
    return offsets


def _normalise_entity_spans(
    entities: Sequence[Mapping[str, Any]],
) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for index, entity in enumerate(entities):
        position = entity.get("position")
        entity_type = entity.get("type")
        if (
            not isinstance(position, list)
            or len(position) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in position)
            or entity_type not in OFFICIAL_ENTITY_TYPES
        ):
            raise NerTrainingDataError(f"entity[{index}] has invalid position/type")
        start, end = position
        if start < 0 or end <= start:
            raise NerTrainingDataError(f"entity[{index}] must have a non-empty raw span")
        spans.append((start, end, str(entity_type)))
    spans.sort(key=lambda item: (item[0], item[1], item[2]))
    for previous, current in zip(spans, spans[1:]):
        if current[0] < previous[1]:
            raise NerTrainingDataError(
                f"overlapping NER spans are not supported: {previous[:2]} and {current[:2]}"
            )
    return spans


def _as_offset_batches(value: Any, record_id: str) -> list[list[tuple[int, int]]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise NerTrainingDataError(f"tokenizer returned no offset_mapping for {record_id}")
    if _is_offset(value[0]):
        return [_normalise_offsets(value)]
    return [_normalise_offsets(batch) for batch in value]


def _as_integer_batches(value: Any, field: str, record_id: str) -> list[list[int]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise NerTrainingDataError(f"tokenizer returned no {field} for {record_id}")
    if isinstance(value[0], int) and not isinstance(value[0], bool):
        batches = [value]
    else:
        batches = value
    normalised: list[list[int]] = []
    for batch in batches:
        if not isinstance(batch, Sequence) or isinstance(batch, (str, bytes)):
            raise NerTrainingDataError(f"tokenizer returned invalid {field} for {record_id}")
        values = list(batch)
        if any(isinstance(item, bool) or not isinstance(item, int) for item in values):
            raise NerTrainingDataError(f"tokenizer returned non-integer {field} for {record_id}")
        normalised.append(values)
    return normalised


def _is_offset(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) == 2
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    )


def _build_training_arguments(
    training_arguments_class: Any,
    config: NerTrainingConfig,
    *,
    output_dir: Path,
    use_cuda: bool,
    has_eval: bool,
) -> Any:
    parameters = inspect.signature(training_arguments_class.__init__).parameters
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "overwrite_output_dir": True,
        "learning_rate": config.learning_rate,
        "num_train_epochs": config.num_train_epochs,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "weight_decay": config.weight_decay,
        "warmup_ratio": config.warmup_ratio,
        "seed": config.seed,
        "data_seed": config.seed,
        "fp16": config.fp16,
        "fp16_full_eval": config.fp16,
        # Save only the selected final artifact. Per-epoch ~500MB checkpoints
        # add I/O without improving this tiny controlled ablation.
        "save_strategy": "no",
        "save_total_limit": config.save_total_limit,
        "logging_strategy": "steps",
        "logging_steps": 1,
        "report_to": [],
        "dataloader_num_workers": config.dataloader_num_workers,
        "dataloader_pin_memory": use_cuda,
        "remove_unused_columns": True,
        "load_best_model_at_end": False,
    }
    eval_key = "eval_strategy" if "eval_strategy" in parameters else "evaluation_strategy"
    kwargs[eval_key] = "epoch" if has_eval else "no"
    if "use_cpu" in parameters:
        kwargs["use_cpu"] = not use_cuda
    elif "no_cuda" in parameters:
        kwargs["no_cuda"] = not use_cuda
    return training_arguments_class(**kwargs)


def _resolve_device(torch: Any, requested: str) -> str:
    cuda_available = bool(torch.cuda.is_available())
    if requested == "cuda" and not cuda_available:
        raise NerTrainingDataError("CUDA was requested but torch.cuda.is_available() is false")
    if requested == "auto":
        return "cuda" if cuda_available else "cpu"
    return requested


def _set_deterministic_seed(torch: Any, set_seed: Any, seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    set_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cuda"):
        cuda_backends = torch.backends.cuda
        if hasattr(cuda_backends, "enable_flash_sdp"):
            cuda_backends.enable_flash_sdp(False)
        if hasattr(cuda_backends, "enable_mem_efficient_sdp"):
            cuda_backends.enable_mem_efficient_sdp(False)
        if hasattr(cuda_backends, "enable_math_sdp"):
            cuda_backends.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False


def _hardware_report(torch: Any, device: str, fp16: bool) -> dict[str, Any]:
    report: dict[str, Any] = {
        "device": device,
        "fp16": fp16,
        "torch_version": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
    }
    if device == "cuda":
        properties = torch.cuda.get_device_properties(0)
        report.update(
            {
                "cuda_device_name": torch.cuda.get_device_name(0),
                "cuda_device_capability": list(torch.cuda.get_device_capability(0)),
                "cuda_device_total_memory_bytes": int(properties.total_memory),
            }
        )
    return report


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _read_jsonl(path: Path) -> list[tuple[int, Mapping[str, Any]]]:
    records: list[tuple[int, Mapping[str, Any]]] = []
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise NerTrainingDataError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
                if not isinstance(record, Mapping):
                    raise NerTrainingDataError(f"{path}:{line_number}: record must be an object")
                records.append((line_number, record))
    except OSError as exc:
        raise NerTrainingDataError(f"cannot read NER split {path}: {exc}") from exc
    return records


def _required_string(raw: Mapping[str, Any], field: str) -> str:
    value = raw.get(field)
    if not isinstance(value, str) or not value:
        raise NerTrainingDataError(f"{field} must be a non-empty string")
    return value


def _string_tuple(raw: Mapping[str, Any], field: str) -> tuple[str, ...]:
    value = raw.get(field)
    if not isinstance(value, list) or not value or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise NerTrainingDataError(f"{field} must be a non-empty list of strings")
    return tuple(value)


def _required_bool(raw: Mapping[str, Any], field: str) -> bool:
    value = raw.get(field)
    if not isinstance(value, bool):
        raise NerTrainingDataError(f"{field} must be a boolean")
    return value


def _positive_int(raw: Mapping[str, Any], field: str) -> int:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise NerTrainingDataError(f"{field} must be a positive integer")
    return value


def _non_negative_int(raw: Mapping[str, Any], field: str) -> int:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise NerTrainingDataError(f"{field} must be a non-negative integer")
    return value


def _positive_number(raw: Mapping[str, Any], field: str) -> float:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise NerTrainingDataError(f"{field} must be a positive number")
    return float(value)


def _bounded_number(
    raw: Mapping[str, Any],
    field: str,
    *,
    minimum: float,
    maximum: float,
) -> float:
    value = raw.get(field)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not minimum <= float(value) <= maximum
    ):
        raise NerTrainingDataError(f"{field} must be between {minimum} and {maximum}")
    return float(value)
