"""Batch inference runner for official-style Clinical NLP submissions."""

from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from clinical_nlp.assertions import (
    RULE_ASSERTION_METHOD,
    RuleBasedAssertionPredictor,
    build_assertion_predictor,
)
from clinical_nlp.extraction import (
    build_default_extractor,
    build_hybrid_extractor,
    build_neural_extractor,
)
from clinical_nlp.linking import (
    ALIAS_METHOD,
    COMBINED_METHOD,
    CROSS_ENCODER_METHOD,
    DEFAULT_CROSS_ENCODER_MODEL_PATH,
    DEFAULT_EMBEDDING_INDEX_DIR,
    DEFAULT_EMBEDDING_MODEL_PATH,
    CandidateSetLinker,
    CrossEncoderSelectionConfig,
    CrossEncoderCandidateLinker,
    CrossEncoderReranker,
    LocalCrossEncoderScorer,
    LinkerConfig,
    TransformerTextEncoder,
)
from clinical_nlp.llm import DEFAULT_SMALL_LLM_PATH, LocalTransformersLLM
from clinical_nlp.runtime.production import (
    DEFAULT_PRODUCTION_CONFIG_PATH,
    ProductionPipelineConfig,
    load_production_config,
    production_config_sha256,
)
from clinical_nlp.terminology import build_default_terminology_indexes
from clinical_nlp.validation.official_schema import (
    ValidationError,
    validate_file_payload,
    validate_submission_package,
)


class EntityPipeline(Protocol):
    def predict(self, text: str) -> list[dict[str, Any]]:
        """Return one validated entity payload for a raw note."""


class EntityExtractor(Protocol):
    def extract(self, text: str) -> list[dict[str, Any]]:
        """Return validated raw-offset entities for one note."""


class CandidateLinker(Protocol):
    def link(
        self,
        text: str,
        entities: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return candidate-linked copies of the input entities."""

    def status_report(self) -> dict[str, Any]:
        """Describe the requested/effective candidate-linking arm."""


class AssertionPredictor(Protocol):
    def predict(
        self,
        text: str,
        entities: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return assertion-labelled copies of the extracted entities."""


@dataclass(frozen=True)
class FileRunResult:
    input_path: str
    output_name: str
    status: str
    entity_count: int
    error: str | None = None


@dataclass(frozen=True)
class BatchRunReport:
    input_dir: str
    output_dir: str
    zip_path: str
    total_files: int
    succeeded: int
    failed: int
    crash_rate: float
    package_validated: bool
    log_path: str | None
    files: tuple[FileRunResult, ...]
    candidate_linking: Mapping[str, Any] | None = None
    assertion_prediction: Mapping[str, Any] | None = None
    production_configuration: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "input_dir": self.input_dir,
            "output_dir": self.output_dir,
            "zip_path": self.zip_path,
            "total_files": self.total_files,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "crash_rate": self.crash_rate,
            "package_validated": self.package_validated,
            "log_path": self.log_path,
            "files": [result.__dict__ for result in self.files],
        }
        if self.candidate_linking is not None:
            payload["candidate_linking"] = dict(self.candidate_linking)
        if self.assertion_prediction is not None:
            payload["assertion_prediction"] = dict(self.assertion_prediction)
        if self.production_configuration is not None:
            payload["production_configuration"] = dict(
                self.production_configuration
            )
        return payload


class BatchInferencePipeline:
    """Compose extraction, assertion prediction, and candidate linking."""

    def __init__(
        self,
        extractor: EntityExtractor,
        assertion_predictor: AssertionPredictor,
        linker: CandidateLinker,
        *,
        production_configuration: Mapping[str, Any] | None = None,
    ):
        self.extractor = extractor
        self.assertion_predictor = assertion_predictor
        self.linker = linker
        self._production_configuration = (
            dict(production_configuration)
            if production_configuration is not None
            else None
        )

    def predict(self, text: str) -> list[dict[str, Any]]:
        extracted = self.extractor.extract(text)
        asserted = self.assertion_predictor.predict(text, extracted)
        linked = self.linker.link(text, asserted)
        validate_file_payload(linked, raw_text=text)
        return linked

    def candidate_linking_report(self) -> dict[str, Any]:
        """Expose the requested/effective arm and per-terminology state."""

        return self.linker.status_report()

    def assertion_prediction_report(self) -> dict[str, Any]:
        """Expose the requested/effective assertion arm and fallback counters."""

        reporter = getattr(self.assertion_predictor, "status_report", None)
        if callable(reporter):
            return reporter()
        return {
            "requested_method": RULE_ASSERTION_METHOD,
            "effective_method": RULE_ASSERTION_METHOD,
            "llm_calls": 0,
        }

    def production_configuration_report(self) -> dict[str, Any] | None:
        """Expose immutable selected-config provenance for batch evidence."""

        if self._production_configuration is None:
            return None
        return dict(self._production_configuration)

    def reset_run_reports(self) -> None:
        """Reset stateful component counters before one batch run."""

        reset_assertions = getattr(self.assertion_predictor, "reset_report", None)
        if callable(reset_assertions):
            reset_assertions()


def build_default_pipeline(
    *,
    training_root: str | Path = "data/training",
    terminology_root: str | Path = "data/terminology/minimal",
    extraction_model: str = "rule",
    model_path: str | Path = "models/us013-neural-ner/checkpoint-final",
    device: str | None = None,
    confidence_threshold: float = 0.0,
    confidence_thresholds: Mapping[str, float] | None = None,
    neural_max_length: int = 512,
    neural_stride: int = 128,
    neural_batch_size: int = 8,
    assertion_method: str = RULE_ASSERTION_METHOD,
    llm_model_path: str | Path = DEFAULT_SMALL_LLM_PATH,
    llm_model_name: str | None = None,
    llm_device: str = "cuda",
    assertion_confidence_threshold: float = 0.8,
    llm_max_input_tokens: int = 4096,
    llm_max_new_tokens: int = 256,
    candidate_method: str = ALIAS_METHOD,
    embedding_model_path: str | Path = DEFAULT_EMBEDDING_MODEL_PATH,
    embedding_index_dir: str | Path = DEFAULT_EMBEDDING_INDEX_DIR,
    embedding_device: str = "cpu",
    cross_encoder_model_path: str | Path = DEFAULT_CROSS_ENCODER_MODEL_PATH,
    cross_encoder_device: str = "cpu",
    cross_encoder_batch_size: int = 32,
    cross_encoder_max_length: int = 256,
    linker_configs: Mapping[str, LinkerConfig] | None = None,
    cross_encoder_configs: Mapping[str, CrossEncoderSelectionConfig] | None = None,
) -> BatchInferencePipeline:
    """Build a local pipeline with explicit extraction and candidate-linking arms.

    Alias retrieval remains the production default. Embedding, combined, and
    cross-encoder modes load local artifacts lazily. Optional candidate neural
    paths fall back to the unchanged alias matcher when an index, checkpoint,
    model dependency, or device is unavailable during ordinary batch use.
    """

    if extraction_model == "rule":
        extractor: EntityExtractor = build_default_extractor(
            training_root=training_root,
            terminology_root=terminology_root,
        )
    elif extraction_model == "neural":
        extractor = build_neural_extractor(
            model_path,
            device=device,
            max_length=neural_max_length,
            stride=neural_stride,
            batch_size=neural_batch_size,
            confidence_threshold=confidence_threshold,
            confidence_thresholds=confidence_thresholds,
        )
    elif extraction_model == "rule_neural_hybrid":
        extractor = build_hybrid_extractor(
            model_path,
            training_root=training_root,
            terminology_root=terminology_root,
            device=device,
            max_length=neural_max_length,
            stride=neural_stride,
            batch_size=neural_batch_size,
            confidence_threshold=confidence_threshold,
            confidence_thresholds=confidence_thresholds,
            fallback_on_neural_error=True,
        )
    else:
        raise ValueError(
            "extraction_model must be rule, neural, or rule_neural_hybrid"
        )

    terminology_indexes = build_default_terminology_indexes(terminology_root)
    embedding_encoder = None
    if candidate_method != ALIAS_METHOD:
        embedding_encoder = TransformerTextEncoder(
            embedding_model_path,
            device=embedding_device,
        )

    if candidate_method == CROSS_ENCODER_METHOD:
        pool_linker = CandidateSetLinker(
            indexes=terminology_indexes,
            configs=linker_configs,
            method=COMBINED_METHOD,
            embedding_index_dir=embedding_index_dir,
            embedding_encoder=embedding_encoder,
        )
        alias_linker = CandidateSetLinker(
            indexes=terminology_indexes,
            configs=linker_configs,
            method=ALIAS_METHOD,
        )
        scorer = LocalCrossEncoderScorer(
            cross_encoder_model_path,
            device=cross_encoder_device,
            batch_size=cross_encoder_batch_size,
            max_length=cross_encoder_max_length,
        )
        linker: CandidateLinker = CrossEncoderCandidateLinker(
            pool_linker,
            CrossEncoderReranker(
                terminology_indexes,
                scorer,
                configs=cross_encoder_configs,
            ),
            alias_linker,
        )
    else:
        linker = CandidateSetLinker(
            indexes=terminology_indexes,
            configs=linker_configs,
            method=candidate_method,
            embedding_index_dir=embedding_index_dir,
            embedding_encoder=embedding_encoder,
        )

    assertion_generator = None
    if assertion_method != RULE_ASSERTION_METHOD:
        assertion_generator = LocalTransformersLLM(
            llm_model_path,
            model_name=llm_model_name,
            device=llm_device,
            max_input_tokens=llm_max_input_tokens,
            max_new_tokens=llm_max_new_tokens,
        )

    return BatchInferencePipeline(
        extractor=extractor,
        assertion_predictor=build_assertion_predictor(
            assertion_method,
            generator=assertion_generator,
            baseline=RuleBasedAssertionPredictor(),
            confidence_threshold=assertion_confidence_threshold,
            max_new_tokens=llm_max_new_tokens,
            fallback_on_error=True,
        ),
        linker=linker,
    )


_PRODUCTION_OVERRIDE_NAMES = frozenset(
    {
        "training_root",
        "terminology_root",
        "extraction_model",
        "model_path",
        "device",
        "confidence_threshold",
        "confidence_thresholds",
        "neural_max_length",
        "neural_stride",
        "neural_batch_size",
        "assertion_method",
        "llm_model_path",
        "llm_model_name",
        "llm_device",
        "assertion_confidence_threshold",
        "llm_max_input_tokens",
        "llm_max_new_tokens",
        "candidate_method",
        "embedding_model_path",
        "embedding_index_dir",
        "embedding_device",
        "cross_encoder_model_path",
        "cross_encoder_device",
        "cross_encoder_batch_size",
        "cross_encoder_max_length",
        "linker_configs",
        "cross_encoder_configs",
    }
)


def build_pipeline_from_production_config(
    config_path: str | Path = DEFAULT_PRODUCTION_CONFIG_PATH,
    **overrides: Any,
) -> BatchInferencePipeline:
    """Build the runtime pipeline from the one versioned production config.

    Overrides are reserved for explicit CLI ablations and diagnostics.  The
    ordinary batch path supplies none, so architecture, calibrated thresholds,
    artifact paths, and candidate limits all come from the validated config.
    """

    unknown = sorted(set(overrides) - _PRODUCTION_OVERRIDE_NAMES)
    if unknown:
        raise TypeError(
            "unsupported production pipeline override(s): " + ", ".join(unknown)
        )
    config = load_production_config(config_path)
    pipeline_kwargs = _production_pipeline_kwargs(config)
    pipeline_kwargs.update(overrides)
    pipeline = build_default_pipeline(**pipeline_kwargs)
    pipeline._production_configuration = {  # noqa: SLF001 - internal constructor metadata.
        "config_id": config.config_id,
        "config_version": config.config_version,
        "schema_version": config.schema_version,
        "selected_configuration": config.selected_configuration,
        "source_path": config.source_path_repo_relative.as_posix(),
        "sha256": production_config_sha256(config.source_path),
        "overrides": sorted(overrides),
    }
    return pipeline


def _production_pipeline_kwargs(
    config: ProductionPipelineConfig,
) -> dict[str, Any]:
    candidate_method = config.candidate.method
    if config.candidate.active_reranker == CROSS_ENCODER_METHOD:
        candidate_method = CROSS_ENCODER_METHOD

    index_parents = {
        path.parent for path in config.candidate.embedding_index_paths.values()
    }
    if len(index_parents) != 1:
        raise ValueError(
            "production embedding index paths must share one parent directory"
        )
    embedding_index_dir = next(iter(index_parents))

    return {
        "extraction_model": config.extraction.method,
        "model_path": config.extraction.neural_model.local_path,
        "device": config.extraction.device,
        # The complete per-type map is authoritative.  The global value is a
        # fallback only for any future supported type omitted by an older
        # config schema (the v1 loader currently requires all five).
        "confidence_threshold": 0.0,
        "confidence_thresholds": config.extraction.neural_confidence_thresholds,
        "neural_max_length": config.extraction.max_length,
        "neural_stride": config.extraction.stride,
        "neural_batch_size": config.extraction.batch_size,
        "assertion_method": config.assertion.method,
        "llm_model_path": config.assertion.llm_model.local_path,
        "llm_model_name": config.assertion.llm_model.model_name,
        "llm_device": config.assertion.device,
        "assertion_confidence_threshold": config.assertion.llm_confidence_threshold,
        "llm_max_input_tokens": config.assertion.max_input_tokens,
        "llm_max_new_tokens": config.assertion.max_new_tokens,
        "candidate_method": candidate_method,
        "embedding_model_path": config.candidate.embedding_model.local_path,
        "embedding_index_dir": embedding_index_dir,
        "embedding_device": config.candidate.embedding_device,
        "cross_encoder_model_path": config.candidate.cross_encoder_model.local_path,
        "cross_encoder_device": config.candidate.cross_encoder_device,
        "cross_encoder_batch_size": config.candidate.cross_encoder_batch_size,
        "cross_encoder_max_length": config.candidate.cross_encoder_max_length,
        "linker_configs": config.linker_configs(),
        "cross_encoder_configs": config.cross_encoder_configs(),
    }


def run_batch_inference(
    input_dir: str | Path = "test/input",
    *,
    output_dir: str | Path = "output",
    zip_path: str | Path = "output.zip",
    log_path: str | Path | None = "batch_inference_errors.jsonl",
    pipeline: EntityPipeline | None = None,
    expected_count: int | None = None,
    validate_package: bool = True,
    clean_output: bool = True,
    production_config_path: str | Path = DEFAULT_PRODUCTION_CONFIG_PATH,
) -> BatchRunReport:
    """Run batch inference, write JSON outputs, and package ``output.zip``."""

    input_root = Path(input_dir)
    output_root = Path(output_dir)
    zip_file = Path(zip_path)
    log_file = Path(log_path) if log_path is not None else None
    model = pipeline or build_pipeline_from_production_config(
        production_config_path
    )
    reset_reports = getattr(model, "reset_run_reports", None)
    if callable(reset_reports):
        reset_reports()

    if clean_output and output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if zip_file.exists():
        zip_file.unlink()
    if log_file is not None and log_file.exists():
        log_file.unlink()

    input_files = _discover_input_files(input_root, expected_count=expected_count)
    results: list[FileRunResult] = []
    for input_path in input_files:
        result = _process_one_file(input_path, output_root, model, log_file)
        results.append(result)

    _write_zip(output_root, zip_file)
    package_validated = False
    if validate_package:
        validate_submission_package(
            zip_file,
            input_dir=input_root,
            allow_unreadable_input_texts=True,
            expected_count=expected_count,
        )
        package_validated = True

    failed = sum(1 for result in results if result.status != "ok")
    succeeded = len(results) - failed
    candidate_linking_reporter = getattr(model, "candidate_linking_report", None)
    candidate_linking = (
        candidate_linking_reporter()
        if callable(candidate_linking_reporter)
        else None
    )
    assertion_reporter = getattr(model, "assertion_prediction_report", None)
    assertion_prediction = (
        assertion_reporter()
        if callable(assertion_reporter)
        else None
    )
    production_config_reporter = getattr(
        model,
        "production_configuration_report",
        None,
    )
    production_configuration = (
        production_config_reporter()
        if callable(production_config_reporter)
        else None
    )
    return BatchRunReport(
        input_dir=str(input_root),
        output_dir=str(output_root),
        zip_path=str(zip_file),
        total_files=len(results),
        succeeded=succeeded,
        failed=failed,
        crash_rate=(failed / len(results)) if results else 0.0,
        package_validated=package_validated,
        log_path=str(log_file) if log_file is not None else None,
        files=tuple(results),
        candidate_linking=candidate_linking,
        assertion_prediction=assertion_prediction,
        production_configuration=production_configuration,
    )


def _process_one_file(
    input_path: Path,
    output_root: Path,
    pipeline: EntityPipeline,
    log_path: Path | None,
) -> FileRunResult:
    output_name = f"output/{input_path.stem}.json"
    output_path = output_root / f"{input_path.stem}.json"
    try:
        # ``Path.read_text`` enables universal-newline translation and would
        # collapse CRLF to LF, shifting every subsequent raw character offset.
        with input_path.open("r", encoding="utf-8", newline="") as handle:
            raw_text = handle.read()
        payload = pipeline.predict(raw_text)
        validate_file_payload(payload, raw_text=raw_text)
        status = "ok"
        error = None
    except Exception as exc:  # noqa: BLE001 - batch must continue per story contract.
        payload = []
        status = "error"
        error = f"{type(exc).__name__}: {exc}"
        _append_error_log(log_path, input_path, error)

    _write_json(output_path, payload)
    return FileRunResult(
        input_path=str(input_path),
        output_name=output_name,
        status=status,
        entity_count=len(payload),
        error=error,
    )


def _discover_input_files(
    input_root: Path,
    *,
    expected_count: int | None,
) -> list[Path]:
    if not input_root.exists():
        raise FileNotFoundError(f"{input_root}: input directory does not exist")
    if not input_root.is_dir():
        raise NotADirectoryError(f"{input_root}: input path is not a directory")

    files = sorted(
        (path for path in input_root.glob("*.txt") if path.is_file()),
        key=_input_sort_key,
    )
    if expected_count is not None:
        expected_names = {f"{index}.txt" for index in range(1, expected_count + 1)}
        files = [path for path in files if path.name in expected_names]
        missing = sorted(expected_names - {path.name for path in files}, key=_name_sort_key)
        if missing:
            raise FileNotFoundError(
                f"{input_root}: missing expected input files: {', '.join(missing)}"
            )
    return files


def _write_json(path: Path, payload: Sequence[dict[str, Any]]) -> None:
    path.write_text(
        json.dumps(list(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_zip(output_root: Path, zip_path: Path) -> None:
    """Write a byte-reproducible submission archive.

    ``ZipFile.write`` copies filesystem mtimes and mode bits into the archive,
    so two otherwise identical production runs would have different SHA-256
    digests.  Freeze the metadata and write the already deterministic UTF-8
    JSON bytes directly instead.
    """

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        zip_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for json_path in sorted(
            output_root.glob("*.json"),
            key=lambda path: _name_sort_key(path.name),
        ):
            info = zipfile.ZipInfo(
                f"output/{json_path.name}",
                date_time=(1980, 1, 1, 0, 0, 0),
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (0o100644 & 0xFFFF) << 16
            archive.writestr(
                info,
                json_path.read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )


def _append_error_log(log_path: Path | None, input_path: Path, error: str) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "input_path": str(input_path),
        "error": error,
        "fallback": "[]",
    }
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _input_sort_key(path: Path) -> tuple[int, int | str]:
    return _name_sort_key(path.name)


def _name_sort_key(name: str) -> tuple[int, int | str]:
    stem = Path(name).stem
    if stem.isdigit():
        return (0, int(stem))
    return (1, name)
