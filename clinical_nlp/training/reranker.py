"""Deterministic pair construction and local fine-tuning for US-017."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from clinical_nlp.linking import (
    COMBINED_METHOD,
    CandidateSetLinker,
    TransformerTextEncoder,
    load_embedding_indexes,
)
from clinical_nlp.linking.candidate_set import DIAGNOSIS, MEDICATION
from clinical_nlp.linking.cross_encoder import (
    CrossEncoderPair,
    build_pair_examples,
)
from clinical_nlp.terminology import ICD10, RXNORM, TerminologyIndex


TRAIN_SPLITS = ("seed", "silver")
EVAL_SPLIT = "dev"
DESCRIPTION_POLICY = "terminology_backed_identifier_summary"
MAX_PARAMETERS = 9_000_000_000
TYPE_TO_TERMINOLOGY = {DIAGNOSIS: ICD10, MEDICATION: RXNORM}


class RerankerTrainingDataError(ValueError):
    """Raised when pairwise data/configuration violates the US-017 contract."""


class RerankerDependencyError(RuntimeError):
    """Raised when local neural dependencies or artifacts are unavailable."""


@dataclass(frozen=True)
class RerankerTrainingConfig:
    name: str
    data_root: str
    input_paths: tuple[str, ...]
    train_splits: tuple[str, ...]
    eval_split: str
    terminology_root: str
    retrieval_method: str
    embedding_model_path: str
    embedding_index_dir: str
    base_model: str
    output_dir: str
    report_path: str
    candidate_description_policy: str
    context_chars: int
    max_hard_negatives_per_entity: int
    max_length: int
    learning_rate: float
    num_train_epochs: int
    train_batch_size: int
    eval_batch_size: int
    weight_decay: float
    seed: int
    device: str
    fp16: bool
    local_files_only: bool


@dataclass(frozen=True)
class PairwiseTrainingExample:
    example_id: str
    record_id: str
    split: str
    entity_key: tuple[int, int, str]
    retrieval_rank: int
    pair: CrossEncoderPair

    @property
    def label(self) -> int:
        if self.pair.label not in {0, 1}:
            raise RerankerTrainingDataError("training pair must have a binary label")
        return int(self.pair.label)


def load_reranker_training_config(
    path: str | Path = "data/training/configs/cross_encoder_training.json",
) -> RerankerTrainingConfig:
    config_path = Path(path)
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise RerankerTrainingDataError(
            f"cannot load cross-encoder config {config_path}: {error}"
        ) from error
    if not isinstance(raw, Mapping):
        raise RerankerTrainingDataError("cross-encoder config must be an object")
    if raw.get("purpose") != "training" or raw.get("uses_labels") is not True:
        raise RerankerTrainingDataError(
            "cross-encoder config must declare purpose=training and uses_labels=true"
        )
    if raw.get("official_test_usage") != "forbidden":
        raise RerankerTrainingDataError("official test usage must be forbidden")
    train_splits = _string_tuple(raw, "train_splits")
    if train_splits != TRAIN_SPLITS:
        raise RerankerTrainingDataError(
            f"train_splits must be exactly {list(TRAIN_SPLITS)}"
        )
    eval_split = _required_string(raw, "eval_split")
    if eval_split != EVAL_SPLIT or eval_split in train_splits:
        raise RerankerTrainingDataError("eval_split must be dev and excluded from fit")
    input_paths = _string_tuple(raw, "input_paths")
    expected = tuple(f"splits/{split}.jsonl" for split in TRAIN_SPLITS)
    if len(input_paths) != len(expected) or any(
        not observed.replace("\\", "/").endswith(suffix)
        for observed, suffix in zip(input_paths, expected, strict=True)
    ):
        raise RerankerTrainingDataError(
            "input_paths must contain seed.jsonl and silver.jsonl only"
        )
    if raw.get("retrieval_method") != COMBINED_METHOD:
        raise RerankerTrainingDataError("US-017 training requires combined retrieval")
    if raw.get("candidate_description_policy") != DESCRIPTION_POLICY:
        raise RerankerTrainingDataError(
            f"candidate_description_policy must be {DESCRIPTION_POLICY}"
        )
    device = _required_string(raw, "device")
    if device not in {"cpu", "cuda"}:
        raise RerankerTrainingDataError("device must be cpu or cuda")
    return RerankerTrainingConfig(
        name=_required_string(raw, "name"),
        data_root=_required_string(raw, "data_root"),
        input_paths=input_paths,
        train_splits=train_splits,
        eval_split=eval_split,
        terminology_root=_required_string(raw, "terminology_root"),
        retrieval_method=_required_string(raw, "retrieval_method"),
        embedding_model_path=_required_string(raw, "embedding_model_path"),
        embedding_index_dir=_required_string(raw, "embedding_index_dir"),
        base_model=_required_string(raw, "base_model"),
        output_dir=_required_string(raw, "output_dir"),
        report_path=_required_string(raw, "report_path"),
        candidate_description_policy=_required_string(
            raw, "candidate_description_policy"
        ),
        context_chars=_non_negative_int(raw, "context_chars"),
        max_hard_negatives_per_entity=_positive_int(
            raw, "max_hard_negatives_per_entity"
        ),
        max_length=_positive_int(raw, "max_length"),
        learning_rate=_positive_number(raw, "learning_rate"),
        num_train_epochs=_positive_int(raw, "num_train_epochs"),
        train_batch_size=_positive_int(raw, "train_batch_size"),
        eval_batch_size=_positive_int(raw, "eval_batch_size"),
        weight_decay=_bounded_number(raw, "weight_decay", 0.0, 1.0),
        seed=_non_negative_int(raw, "seed"),
        device=device,
        fp16=_required_bool(raw, "fp16"),
        local_files_only=_required_bool(raw, "local_files_only"),
    )


def load_reranker_records(
    root: str | Path,
    *,
    splits: tuple[str, ...],
) -> list[Mapping[str, Any]]:
    from clinical_nlp.extraction.metrics import load_gold_records

    if any(split not in {*TRAIN_SPLITS, EVAL_SPLIT} for split in splits):
        raise RerankerTrainingDataError(
            "reranker records may use seed, silver, or dev only"
        )
    records = load_gold_records(root, splits=splits)
    for record in records:
        if record.get("split") not in splits:
            raise RerankerTrainingDataError(
                f"record {record.get('id')} has unexpected split {record.get('split')}"
            )
    return records


def build_pairwise_examples(
    records: Sequence[Mapping[str, Any]],
    terminology_indexes: Mapping[str, TerminologyIndex],
    pool_linker: CandidateSetLinker,
    *,
    context_chars: int = 128,
    max_hard_negatives_per_entity: int = 4,
) -> tuple[PairwiseTrainingExample, ...]:
    if pool_linker.method != COMBINED_METHOD:
        raise RerankerTrainingDataError("pair builder requires one combined pool linker")
    if max_hard_negatives_per_entity <= 0:
        raise RerankerTrainingDataError("max hard negatives must be positive")

    examples: list[PairwiseTrainingExample] = []
    for record in sorted(records, key=lambda row: str(row.get("id", ""))):
        record_id = str(record.get("id", ""))
        split = str(record.get("split", ""))
        raw_text = record.get("text")
        if not record_id or not isinstance(raw_text, str):
            raise RerankerTrainingDataError("pair records require id and raw text")
        entities = sorted(
            record.get("entities", []),
            key=lambda entity: (
                int(entity["position"][0]),
                int(entity["position"][1]),
                str(entity["type"]),
            ),
        )
        for entity in entities:
            entity_type = str(entity.get("type", ""))
            terminology = TYPE_TO_TERMINOLOGY.get(entity_type)
            if terminology is None:
                continue
            gold_codes = tuple(str(code) for code in entity.get("candidates", []))
            if not gold_codes:
                continue
            pool = tuple(pool_linker.retrieval_pool(entity))
            all_pairs = build_pair_examples(
                raw_text,
                entity,
                pool,
                terminology_indexes[terminology],
                positive_codes=gold_codes,
                context_chars=context_chars,
            )
            ranks = {candidate.code: rank for rank, candidate in enumerate(pool, start=1)}
            hard_negative_codes = [
                candidate.code for candidate in pool if candidate.code not in set(gold_codes)
            ][:max_hard_negatives_per_entity]
            selected_codes = set(gold_codes) | set(hard_negative_codes)
            start, end = entity["position"]
            entity_key = (int(start), int(end), entity_type)
            for pair in all_pairs:
                if pair.code not in selected_codes:
                    continue
                payload = {
                    "record_id": record_id,
                    "split": split,
                    "entity_key": list(entity_key),
                    "candidate_code": pair.code,
                    "retrieval_rank": ranks[pair.code],
                }
                examples.append(
                    PairwiseTrainingExample(
                        example_id=_canonical_sha256(payload),
                        record_id=record_id,
                        split=split,
                        entity_key=entity_key,
                        retrieval_rank=ranks[pair.code],
                        pair=pair,
                    )
                )
    if pool_linker.fallback_reasons:
        raise RerankerTrainingDataError(
            f"combined retrieval used fallback: {pool_linker.fallback_reasons}"
        )
    if not examples:
        raise RerankerTrainingDataError("pair builder produced no labeled examples")
    return tuple(
        sorted(
            examples,
            key=lambda row: (
                row.record_id,
                row.entity_key,
                row.retrieval_rank,
                row.pair.code,
            ),
        )
    )


def pairwise_data_summary(
    examples: Sequence[PairwiseTrainingExample],
) -> dict[str, Any]:
    labels = Counter(example.label for example in examples)
    terminology_labels = {
        terminology: Counter() for terminology in (ICD10, RXNORM)
    }
    groups = set()
    for example in examples:
        terminology_labels[example.pair.terminology][example.label] += 1
        groups.add((example.record_id, example.entity_key))
    return {
        "pairs": len(examples),
        "entity_groups": len(groups),
        "documents": len({example.record_id for example in examples}),
        "positive": labels[1],
        "negative": labels[0],
        "positive_rate": labels[1] / len(examples) if examples else 0.0,
        "per_terminology": {
            terminology: {
                "positive": counts[1],
                "negative": counts[0],
                "pairs": counts[1] + counts[0],
            }
            for terminology, counts in terminology_labels.items()
        },
    }


def validate_reranker_training_readiness(
    config: RerankerTrainingConfig,
) -> dict[str, Any]:
    train_examples, eval_examples, governance = _prepare_pairwise_data(config)
    return {
        "schema_version": "clinical-nlp-us017-training-readiness-v1",
        "passed": True,
        "train_splits": list(config.train_splits),
        "eval_split": config.eval_split,
        "training": pairwise_data_summary(train_examples),
        "evaluation": pairwise_data_summary(eval_examples),
        "data_governance": governance,
        "candidate_description_policy": config.candidate_description_policy,
        "retrieval_method": config.retrieval_method,
    }


def train_cross_encoder(config: RerankerTrainingConfig) -> dict[str, Any]:
    train_examples, eval_examples, governance = _prepare_pairwise_data(config)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise RerankerDependencyError(
            "cross-encoder training requires torch and transformers"
        ) from error
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RerankerDependencyError("CUDA training requested but unavailable")
    if config.fp16 and config.device != "cuda":
        raise RerankerTrainingDataError("fp16 requires CUDA")

    _set_seed(torch, config.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        config.base_model,
        local_files_only=config.local_files_only,
        fix_mistral_regex=False,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        config.base_model,
        num_labels=1,
        local_files_only=config.local_files_only,
        ignore_mismatched_sizes=True,
    )
    parameter_count = sum(int(parameter.numel()) for parameter in model.parameters())
    if parameter_count > MAX_PARAMETERS:
        raise RerankerTrainingDataError(
            f"model has {parameter_count} parameters, exceeding {MAX_PARAMETERS}"
        )
    model.config.problem_type = "regression"
    model.to(config.device)

    train_tensors = _tokenize_examples(
        tokenizer, train_examples, max_length=config.max_length, torch=torch
    )
    eval_tensors = _tokenize_examples(
        tokenizer, eval_examples, max_length=config.max_length, torch=torch
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    train_summary = pairwise_data_summary(train_examples)
    pos_weight = torch.tensor(
        [train_summary["negative"] / train_summary["positive"]],
        dtype=torch.float32,
        device=config.device,
    )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler("cuda", enabled=config.fp16)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed)
    if config.device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()
    losses: list[float] = []
    model.train()
    count = len(train_examples)
    for _epoch in range(config.num_train_epochs):
        permutation = torch.randperm(count, generator=generator)
        for start in range(0, count, config.train_batch_size):
            indexes = permutation[start : start + config.train_batch_size]
            inputs = {
                key: value.index_select(0, indexes).to(config.device)
                for key, value in train_tensors.items()
                if key != "labels"
            }
            labels = train_tensors["labels"].index_select(0, indexes).to(config.device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=config.device,
                dtype=torch.float16,
                enabled=config.fp16,
            ):
                logits = model(**inputs).logits[:, 0]
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
    if config.device == "cuda":
        torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - started

    model.eval()
    train_metrics = _evaluate_pair_classifier(
        model,
        train_tensors,
        batch_size=config.eval_batch_size,
        device=config.device,
        criterion=criterion,
        torch=torch,
    )
    eval_metrics = _evaluate_pair_classifier(
        model,
        eval_tensors,
        batch_size=config.eval_batch_size,
        device=config.device,
        criterion=criterion,
        torch=torch,
    )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    weights_path = output_dir / "model.safetensors"
    report = {
        "schema_version": "clinical-nlp-us017-training-v1",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "name": config.name,
        "model": {
            "base_model": config.base_model,
            "checkpoint_path": str(output_dir),
            "parameter_count": parameter_count,
            "uses_external_api": False,
            "local_files_only": config.local_files_only,
            "weights_sha256": _sha256_file(weights_path),
            "weights_bytes": weights_path.stat().st_size,
        },
        "data": {
            "training": train_summary,
            "evaluation": pairwise_data_summary(eval_examples),
            "governance": governance,
            "candidate_description_policy": config.candidate_description_policy,
        },
        "hyperparameters": {
            "seed": config.seed,
            "learning_rate": config.learning_rate,
            "num_train_epochs": config.num_train_epochs,
            "train_batch_size": config.train_batch_size,
            "eval_batch_size": config.eval_batch_size,
            "weight_decay": config.weight_decay,
            "max_length": config.max_length,
            "positive_class_weight": float(pos_weight.item()),
            "fp16": config.fp16,
        },
        "execution": {
            "device": config.device,
            "elapsed_seconds": elapsed_seconds,
            "steps": len(losses),
            "final_step_loss": losses[-1],
            "mean_step_loss": sum(losses) / len(losses),
            "peak_torch_vram_allocated_bytes": (
                int(torch.cuda.max_memory_allocated())
                if config.device == "cuda"
                else None
            ),
            "peak_torch_vram_reserved_bytes": (
                int(torch.cuda.max_memory_reserved())
                if config.device == "cuda"
                else None
            ),
            "gpu_name": (
                torch.cuda.get_device_name(0) if config.device == "cuda" else None
            ),
            "torch_version": torch.__version__,
        },
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
    }
    report_path = Path(config.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def _prepare_pairwise_data(
    config: RerankerTrainingConfig,
) -> tuple[
    tuple[PairwiseTrainingExample, ...],
    tuple[PairwiseTrainingExample, ...],
    dict[str, Any],
]:
    from clinical_nlp.data import check_test_set_leakage, validate_training_data
    from clinical_nlp.terminology import build_default_terminology_indexes

    validate_training_data(config.data_root)
    leakage = check_test_set_leakage(config.data_root, scope="candidate_linking")
    if not leakage.passed:
        raise RerankerTrainingDataError(
            f"test-set leakage guard blocked training: {leakage.to_dict()}"
        )
    indexes = build_default_terminology_indexes(config.terminology_root)
    embedding_indexes = load_embedding_indexes(
        config.embedding_index_dir,
        require_all=True,
        terminology_indexes=indexes,
    )
    encoder = TransformerTextEncoder(
        config.embedding_model_path,
        device=config.device,
        batch_size=32,
    )
    pool_linker = CandidateSetLinker(
        indexes=indexes,
        method=COMBINED_METHOD,
        embedding_indexes=embedding_indexes,
        embedding_encoder=encoder,
    )
    train_records = load_reranker_records(
        config.data_root, splits=config.train_splits
    )
    eval_records = load_reranker_records(
        config.data_root, splits=(config.eval_split,)
    )
    train_examples = build_pairwise_examples(
        train_records,
        indexes,
        pool_linker,
        context_chars=config.context_chars,
        max_hard_negatives_per_entity=config.max_hard_negatives_per_entity,
    )
    eval_examples = build_pairwise_examples(
        eval_records,
        indexes,
        pool_linker,
        context_chars=config.context_chars,
        max_hard_negatives_per_entity=config.max_hard_negatives_per_entity,
    )
    train_ids = {str(record["id"]) for record in train_records}
    eval_ids = {str(record["id"]) for record in eval_records}
    if train_ids & eval_ids:
        raise RerankerTrainingDataError("train/dev document ids overlap")
    train_hashes = {_text_sha256(str(record["text"])) for record in train_records}
    eval_hashes = {_text_sha256(str(record["text"])) for record in eval_records}
    if train_hashes & eval_hashes:
        raise RerankerTrainingDataError("train/dev raw document hashes overlap")
    governance = {
        "optimizer_splits": list(config.train_splits),
        "eval_split": config.eval_split,
        "train_eval_document_ids_disjoint": True,
        "train_eval_document_hashes_disjoint": True,
        "official_test_usage": "forbidden",
        "input_zip_used": False,
        "leakage_guard": leakage.to_dict(),
    }
    return train_examples, eval_examples, governance


def _tokenize_examples(tokenizer: Any, examples: Sequence[PairwiseTrainingExample], *, max_length: int, torch: Any) -> dict[str, Any]:
    encoded = tokenizer(
        [example.pair.pair_a for example in examples],
        [example.pair.pair_b for example in examples],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    tensors = {key: value.cpu() for key, value in encoded.items()}
    tensors["labels"] = torch.tensor(
        [example.label for example in examples], dtype=torch.float32
    )
    return tensors


def _evaluate_pair_classifier(model: Any, tensors: Mapping[str, Any], *, batch_size: int, device: str, criterion: Any, torch: Any) -> dict[str, float | int]:
    scores: list[float] = []
    labels_all: list[int] = []
    losses: list[float] = []
    count = int(tensors["labels"].shape[0])
    with torch.inference_mode():
        for start in range(0, count, batch_size):
            end = min(count, start + batch_size)
            inputs = {
                key: value[start:end].to(device)
                for key, value in tensors.items()
                if key != "labels"
            }
            labels = tensors["labels"][start:end].to(device)
            logits = model(**inputs).logits[:, 0]
            losses.append(float(criterion(logits, labels).detach().cpu()))
            scores.extend(
                float(value)
                for value in torch.sigmoid(logits).detach().cpu().tolist()
            )
            labels_all.extend(int(value) for value in labels.detach().cpu().tolist())
    predictions = [int(score >= 0.5) for score in scores]
    correct = sum(int(prediction == label) for prediction, label in zip(predictions, labels_all, strict=True))
    positives = [score for score, label in zip(scores, labels_all, strict=True) if label == 1]
    negatives = [score for score, label in zip(scores, labels_all, strict=True) if label == 0]
    return {
        "pairs": count,
        "loss": sum(losses) / len(losses),
        "accuracy_at_0_5": correct / count,
        "positive_score_mean": sum(positives) / len(positives),
        "negative_score_mean": sum(negatives) / len(negatives),
    }


def _set_seed(torch: Any, seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _required_string(raw: Mapping[str, Any], field: str) -> str:
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        raise RerankerTrainingDataError(f"{field} must be a non-empty string")
    return value


def _string_tuple(raw: Mapping[str, Any], field: str) -> tuple[str, ...]:
    value = raw.get(field)
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise RerankerTrainingDataError(f"{field} must be a list of strings")
    return tuple(value)


def _positive_int(raw: Mapping[str, Any], field: str) -> int:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RerankerTrainingDataError(f"{field} must be a positive integer")
    return value


def _non_negative_int(raw: Mapping[str, Any], field: str) -> int:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RerankerTrainingDataError(f"{field} must be a non-negative integer")
    return value


def _positive_number(raw: Mapping[str, Any], field: str) -> float:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise RerankerTrainingDataError(f"{field} must be positive")
    return float(value)


def _bounded_number(raw: Mapping[str, Any], field: str, minimum: float, maximum: float) -> float:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RerankerTrainingDataError(f"{field} must be numeric")
    value = float(value)
    if not minimum <= value <= maximum:
        raise RerankerTrainingDataError(
            f"{field} must be between {minimum} and {maximum}"
        )
    return value


def _required_bool(raw: Mapping[str, Any], field: str) -> bool:
    value = raw.get(field)
    if not isinstance(value, bool):
        raise RerankerTrainingDataError(f"{field} must be boolean")
    return value


__all__ = [
    "DESCRIPTION_POLICY",
    "EVAL_SPLIT",
    "TRAIN_SPLITS",
    "PairwiseTrainingExample",
    "RerankerDependencyError",
    "RerankerTrainingConfig",
    "RerankerTrainingDataError",
    "build_pairwise_examples",
    "load_reranker_records",
    "load_reranker_training_config",
    "pairwise_data_summary",
    "train_cross_encoder",
    "validate_reranker_training_readiness",
]
