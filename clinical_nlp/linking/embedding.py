"""Offline deterministic embedding indexes for terminology retrieval.

The index format intentionally keeps ICD-10 and RxNorm in separate ``.npz``
files.  It contains only normalized float vectors and terminology metadata;
the Transformer model remains a separate local runtime artifact.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from clinical_nlp.terminology import (
    ICD10,
    RXNORM,
    IndexedName,
    TerminologyIndex,
)
from clinical_nlp.terminology.ingestion import SUPPORTED_TERMINOLOGIES


EMBEDDING_INDEX_SCHEMA_VERSION = "clinical-nlp-embedding-index-v2"
ENCODER_COMPATIBILITY_SCHEMA_VERSION = "clinical-nlp-embedding-encoder-v1"
DEFAULT_EMBEDDING_ROOT = Path("models/us015-multilingual-embedding")
DEFAULT_EMBEDDING_MODEL_PATH = DEFAULT_EMBEDDING_ROOT / "model"
DEFAULT_EMBEDDING_INDEX_DIR = DEFAULT_EMBEDDING_ROOT / "indexes"
DEFAULT_EMBEDDING_MODEL_ID = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    "@e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
)
DEFAULT_EMBEDDING_WEIGHTS_SHA256 = (
    "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b"
)
EMBEDDING_INDEX_FILENAMES = {
    ICD10: "icd10.npz",
    RXNORM: "rxnorm.npz",
}

_KIND_ORDER = {"preferred": 0, "synonym": 1, "alias": 2}
_REQUIRED_ARRAYS = frozenset(
    {
        "schema_version",
        "terminology",
        "model_id",
        "encoder_fingerprint",
        "source_fingerprint",
        "codes",
        "texts",
        "normalized_texts",
        "kinds",
        "provenances",
        "vectors",
    }
)


class EmbeddingRetrievalError(RuntimeError):
    """Raised when a local embedding model or index cannot be used safely."""


@runtime_checkable
class TextEncoder(Protocol):
    """Minimal encoder contract shared by the builder and query path."""

    model_id: str

    @property
    def compatibility_fingerprint(self) -> str:
        """Identify model/tokenizer content and the deterministic encoding contract."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return one finite dense vector per input text."""


@dataclass(frozen=True)
class EmbeddingHit:
    """One code-level embedding retrieval result."""

    code: str
    score: float
    terminology: str
    text: str
    kind: str
    provenance: str

    @property
    def evidence(self) -> str:
        return f"embedding:{self.kind}:{self.text}"


@dataclass(frozen=True)
class EmbeddingIndex:
    """In-memory dense index backed by a deterministic local ``.npz`` file."""

    terminology: str
    model_id: str
    encoder_fingerprint: str
    source_fingerprint: str
    codes: tuple[str, ...]
    texts: tuple[str, ...]
    normalized_texts: tuple[str, ...]
    kinds: tuple[str, ...]
    provenances: tuple[str, ...]
    vectors: np.ndarray

    def __post_init__(self) -> None:
        _require_supported_terminology(self.terminology)
        count = len(self.codes)
        metadata_lengths = {
            len(self.texts),
            len(self.normalized_texts),
            len(self.kinds),
            len(self.provenances),
        }
        if metadata_lengths != {count}:
            raise EmbeddingRetrievalError("embedding index metadata lengths do not match")
        if self.vectors.ndim != 2 or self.vectors.shape[0] != count:
            raise EmbeddingRetrievalError(
                "embedding index vectors must be a 2D matrix with one row per entry"
            )
        if count == 0 or self.vectors.shape[1] == 0:
            raise EmbeddingRetrievalError("embedding index must contain non-empty vectors")
        if not np.isfinite(self.vectors).all():
            raise EmbeddingRetrievalError("embedding index vectors must be finite")
        norms = np.linalg.norm(self.vectors, axis=1)
        if not np.allclose(norms, 1.0, rtol=1e-5, atol=1e-6):
            raise EmbeddingRetrievalError(
                "embedding index vectors must be L2-normalized for cosine retrieval"
            )
        if not self.model_id:
            raise EmbeddingRetrievalError("embedding index model_id must not be empty")
        _require_sha256(self.encoder_fingerprint, "encoder_fingerprint")
        expected_fingerprint = _source_fingerprint(
            self.codes,
            self.texts,
            self.normalized_texts,
            self.kinds,
            self.provenances,
        )
        if self.source_fingerprint != expected_fingerprint:
            raise EmbeddingRetrievalError(
                "embedding index source fingerprint does not match its metadata"
            )

    @property
    def entry_count(self) -> int:
        return len(self.codes)

    @property
    def dimension(self) -> int:
        return int(self.vectors.shape[1])

    def validate_terminology(self, terminology_index: TerminologyIndex) -> None:
        """Reject a stale index built from different live terminology rows."""

        if terminology_index.terminology != self.terminology:
            raise EmbeddingRetrievalError(
                f"embedding index contains {self.terminology!r}, but live terminology "
                f"is {terminology_index.terminology!r}"
            )
        live_fingerprint = terminology_source_fingerprint(terminology_index)
        if live_fingerprint != self.source_fingerprint:
            raise EmbeddingRetrievalError(
                f"{self.terminology} embedding index is stale relative to the live "
                "terminology rows; rebuild the index: "
                f"{self.source_fingerprint!r} != {live_fingerprint!r}"
            )

    def query(
        self,
        query_texts: str | Sequence[str],
        encoder: TextEncoder,
        *,
        top_k: int | None = 20,
        min_score: float = -1.0,
    ) -> tuple[EmbeddingHit, ...]:
        """Retrieve unique codes ordered by cosine score descending, then code."""

        queries = (query_texts,) if isinstance(query_texts, str) else tuple(query_texts)
        queries = tuple(text for text in queries if text.strip())
        if not queries:
            return ()
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive or None")
        if encoder.model_id != self.model_id:
            raise EmbeddingRetrievalError(
                "query encoder model_id does not match the embedding index: "
                f"{encoder.model_id!r} != {self.model_id!r}"
            )
        encoder_fingerprint = _encoder_fingerprint(encoder)
        if encoder_fingerprint != self.encoder_fingerprint:
            raise EmbeddingRetrievalError(
                "query encoder compatibility fingerprint does not match the "
                "embedding index; rebuild the index or use the original local "
                f"model/tokenizer/encoding settings: {encoder_fingerprint!r} != "
                f"{self.encoder_fingerprint!r}"
            )

        query_vectors = _normalized_vectors(
            encoder.encode(queries),
            expected_rows=len(queries),
            context="query encoder",
        )
        if query_vectors.shape[1] != self.dimension:
            raise EmbeddingRetrievalError(
                "query vector dimension does not match the embedding index: "
                f"{query_vectors.shape[1]} != {self.dimension}"
            )

        similarities = self.vectors @ query_vectors.T
        best_row_scores = np.max(similarities, axis=1)
        best_by_code: dict[str, EmbeddingHit] = {}
        for row, raw_score in enumerate(best_row_scores):
            score = float(raw_score)
            if not math.isfinite(score) or score < min_score:
                continue
            hit = EmbeddingHit(
                code=self.codes[row],
                score=score,
                terminology=self.terminology,
                text=self.texts[row],
                kind=self.kinds[row],
                provenance=self.provenances[row],
            )
            current = best_by_code.get(hit.code)
            if current is None or _hit_sort_key(hit) < _hit_sort_key(current):
                best_by_code[hit.code] = hit

        ordered = tuple(sorted(best_by_code.values(), key=_hit_sort_key))
        return ordered if top_k is None else ordered[:top_k]

    def save(self, path: str | Path) -> Path:
        """Write a deterministic, pickle-free compressed NumPy archive."""

        output_path = Path(path)
        if output_path.suffix != ".npz":
            raise ValueError("embedding index path must use the .npz extension")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            schema_version=np.asarray(EMBEDDING_INDEX_SCHEMA_VERSION),
            terminology=np.asarray(self.terminology),
            model_id=np.asarray(self.model_id),
            encoder_fingerprint=np.asarray(self.encoder_fingerprint),
            source_fingerprint=np.asarray(self.source_fingerprint),
            codes=np.asarray(self.codes, dtype=np.str_),
            texts=np.asarray(self.texts, dtype=np.str_),
            normalized_texts=np.asarray(self.normalized_texts, dtype=np.str_),
            kinds=np.asarray(self.kinds, dtype=np.str_),
            provenances=np.asarray(self.provenances, dtype=np.str_),
            vectors=np.asarray(self.vectors, dtype=np.float32),
        )
        return output_path


class TransformerTextEncoder:
    """Mean-pool a Transformer loaded strictly from a local model directory."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_EMBEDDING_MODEL_PATH,
        *,
        device: str = "cpu",
        batch_size: int = 32,
        max_length: int = 128,
        model_id: str | None = None,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        self.model_path = Path(model_path)
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.model_id = model_id or DEFAULT_EMBEDDING_MODEL_ID
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._compatibility_fingerprint: str | None = None

    @property
    def compatibility_fingerprint(self) -> str:
        """Hash the local model/tokenizer plus the exact encoding contract."""

        if self._compatibility_fingerprint is None:
            artifact_rows = _model_artifact_rows(
                self.model_path,
                require_pinned_weights=self.model_id == DEFAULT_EMBEDDING_MODEL_ID,
            )
            payload = {
                "schema_version": ENCODER_COMPATIBILITY_SCHEMA_VERSION,
                "model_id": self.model_id,
                "encoding_backend": "transformers-auto-attention-mask-mean-pool-l2-v1",
                "max_length": self.max_length,
                "artifacts": artifact_rows,
            }
            self._compatibility_fingerprint = _canonical_sha256(payload)
        return self._compatibility_fingerprint

    @property
    def parameter_count(self) -> int:
        """Return the measured local model size, loading it offline if needed."""

        self._load()
        assert self._model is not None
        return sum(int(parameter.numel()) for parameter in self._model.parameters())

    def runtime_metadata(self) -> dict[str, object]:
        """Describe the loaded self-hosted backend for build evidence."""

        return {
            "model_id": self.model_id,
            "model_path": self.model_path.as_posix(),
            "compatibility_fingerprint": self.compatibility_fingerprint,
            "device": self.device,
            "parameter_count": self.parameter_count,
            "uses_external_api": False,
            "normal_inference_network_required": False,
        }

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        rows = tuple(str(text) for text in texts)
        if not rows:
            raise EmbeddingRetrievalError("encoder requires at least one text")
        self._load()
        assert self._torch is not None
        assert self._tokenizer is not None
        assert self._model is not None

        batches: list[np.ndarray] = []
        torch = self._torch
        with torch.inference_mode():
            for start in range(0, len(rows), self.batch_size):
                batch = rows[start : start + self.batch_size]
                encoded = self._tokenizer(
                    list(batch),
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                outputs = self._model(**encoded)
                token_vectors = outputs.last_hidden_state
                attention_mask = encoded["attention_mask"].unsqueeze(-1)
                masked = token_vectors * attention_mask
                pooled = masked.sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1)
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                batches.append(normalized.detach().cpu().to(torch.float32).numpy())

        return np.concatenate(batches, axis=0)

    def _load(self) -> None:
        if self._model is not None:
            return
        if not self.model_path.is_dir():
            raise EmbeddingRetrievalError(
                f"local embedding model directory does not exist: {self.model_path}"
            )
        # Validate the registered artifact before Transformers opens any weights.
        self.compatibility_fingerprint
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:  # pragma: no cover - environment-specific guard
            raise EmbeddingRetrievalError(
                "torch and transformers are required for local embedding inference"
            ) from error
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise EmbeddingRetrievalError(
                f"CUDA embedding device requested but unavailable: {self.device}"
            )
        torch.manual_seed(0)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_path),
                local_files_only=True,
            )
            model = AutoModel.from_pretrained(
                str(self.model_path),
                local_files_only=True,
            )
        except (OSError, ValueError) as error:
            raise EmbeddingRetrievalError(
                f"failed to load local embedding model from {self.model_path}: {error}"
            ) from error
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model.to(self.device)
        self._model.eval()


def build_embedding_index(
    terminology_index: TerminologyIndex,
    encoder: TextEncoder,
    output_path: str | Path | None = None,
) -> EmbeddingIndex:
    """Encode every deterministic name row in one terminology index."""

    entries = _ordered_unique_entries(terminology_index)
    texts = tuple(entry.text for entry in entries)
    encoder_fingerprint = _encoder_fingerprint(encoder)
    vectors = _normalized_vectors(
        encoder.encode(texts),
        expected_rows=len(entries),
        context=f"{terminology_index.terminology} index builder",
    )
    vectors.setflags(write=False)
    index = EmbeddingIndex(
        terminology=terminology_index.terminology,
        model_id=encoder.model_id,
        encoder_fingerprint=encoder_fingerprint,
        source_fingerprint=_source_fingerprint(
            tuple(entry.code for entry in entries),
            texts,
            tuple(entry.normalized_text for entry in entries),
            tuple(entry.kind for entry in entries),
            tuple(entry.provenance for entry in entries),
        ),
        codes=tuple(entry.code for entry in entries),
        texts=texts,
        normalized_texts=tuple(entry.normalized_text for entry in entries),
        kinds=tuple(entry.kind for entry in entries),
        provenances=tuple(entry.provenance for entry in entries),
        vectors=vectors,
    )
    if output_path is not None:
        index.save(output_path)
    return index


def build_embedding_indexes(
    terminology_indexes: Mapping[str, TerminologyIndex],
    encoder: TextEncoder,
    output_dir: str | Path = DEFAULT_EMBEDDING_INDEX_DIR,
) -> dict[str, EmbeddingIndex]:
    """Build and persist the separate ICD-10 and RxNorm index files."""

    output_root = Path(output_dir)
    built: dict[str, EmbeddingIndex] = {}
    for terminology in SUPPORTED_TERMINOLOGIES:
        terminology_index = terminology_indexes.get(terminology)
        if terminology_index is None:
            raise EmbeddingRetrievalError(
                f"missing terminology index required for embedding build: {terminology}"
            )
        if terminology_index.terminology != terminology:
            raise EmbeddingRetrievalError(
                f"terminology mapping key {terminology!r} contains "
                f"{terminology_index.terminology!r} data"
            )
        built[terminology] = build_embedding_index(
            terminology_index,
            encoder,
            output_root / EMBEDDING_INDEX_FILENAMES[terminology],
        )
    return built


def load_embedding_index(
    path: str | Path,
    *,
    expected_terminology: str | None = None,
    terminology_index: TerminologyIndex | None = None,
) -> EmbeddingIndex:
    """Load and validate a pickle-free embedding index archive."""

    index_path = Path(path)
    if not index_path.is_file():
        raise EmbeddingRetrievalError(f"embedding index file does not exist: {index_path}")
    try:
        with np.load(index_path, allow_pickle=False) as archive:
            missing = sorted(_REQUIRED_ARRAYS - set(archive.files))
            if missing:
                raise EmbeddingRetrievalError(
                    f"{index_path}: missing embedding index arrays: {missing}"
                )
            schema_version = _scalar_string(archive["schema_version"], "schema_version")
            if schema_version != EMBEDDING_INDEX_SCHEMA_VERSION:
                raise EmbeddingRetrievalError(
                    f"{index_path}: unsupported embedding index schema {schema_version!r}"
                )
            terminology = _scalar_string(archive["terminology"], "terminology")
            model_id = _scalar_string(archive["model_id"], "model_id")
            encoder_fingerprint = _scalar_string(
                archive["encoder_fingerprint"], "encoder_fingerprint"
            )
            source_fingerprint = _scalar_string(
                archive["source_fingerprint"], "source_fingerprint"
            )
            codes = _string_tuple(archive["codes"], "codes")
            texts = _string_tuple(archive["texts"], "texts")
            normalized_texts = _string_tuple(
                archive["normalized_texts"], "normalized_texts"
            )
            kinds = _string_tuple(archive["kinds"], "kinds")
            provenances = _string_tuple(archive["provenances"], "provenances")
            vectors = np.asarray(archive["vectors"], dtype=np.float32).copy()
    except EmbeddingRetrievalError:
        raise
    except (OSError, ValueError, KeyError) as error:
        raise EmbeddingRetrievalError(
            f"failed to load embedding index {index_path}: {error}"
        ) from error

    if expected_terminology is not None and terminology != expected_terminology:
        raise EmbeddingRetrievalError(
            f"{index_path}: expected {expected_terminology!r}, found {terminology!r}"
        )
    vectors.setflags(write=False)
    index = EmbeddingIndex(
        terminology=terminology,
        model_id=model_id,
        encoder_fingerprint=encoder_fingerprint,
        source_fingerprint=source_fingerprint,
        codes=codes,
        texts=texts,
        normalized_texts=normalized_texts,
        kinds=kinds,
        provenances=provenances,
        vectors=vectors,
    )
    if terminology_index is not None:
        index.validate_terminology(terminology_index)
    return index


def load_embedding_indexes(
    index_dir: str | Path = DEFAULT_EMBEDDING_INDEX_DIR,
    *,
    require_all: bool = True,
    terminology_indexes: Mapping[str, TerminologyIndex] | None = None,
) -> dict[str, EmbeddingIndex]:
    """Load separate terminology artifacts without ever mixing their rows."""

    root = Path(index_dir)
    loaded: dict[str, EmbeddingIndex] = {}
    missing: list[Path] = []
    for terminology in SUPPORTED_TERMINOLOGIES:
        path = root / EMBEDDING_INDEX_FILENAMES[terminology]
        if not path.is_file():
            missing.append(path)
            continue
        if terminology_indexes is not None and terminology not in terminology_indexes:
            raise EmbeddingRetrievalError(
                f"missing live terminology index required to validate {terminology}"
            )
        loaded[terminology] = load_embedding_index(
            path,
            expected_terminology=terminology,
            terminology_index=(
                terminology_indexes.get(terminology)
                if terminology_indexes is not None
                else None
            ),
        )
    if require_all and missing:
        raise EmbeddingRetrievalError(
            "missing required embedding index file(s): "
            + ", ".join(str(path) for path in missing)
        )
    return loaded


def terminology_source_fingerprint(index: TerminologyIndex) -> str:
    """Fingerprint the live code/name/provenance rows used by an embedding index."""

    entries = _ordered_unique_entries(index)
    return _source_fingerprint(
        tuple(entry.code for entry in entries),
        tuple(entry.text for entry in entries),
        tuple(entry.normalized_text for entry in entries),
        tuple(entry.kind for entry in entries),
        tuple(entry.provenance for entry in entries),
    )


def _encoder_fingerprint(encoder: TextEncoder) -> str:
    try:
        fingerprint = encoder.compatibility_fingerprint
    except (AttributeError, OSError, ValueError) as error:
        raise EmbeddingRetrievalError(
            "text encoder must expose an offline compatibility_fingerprint"
        ) from error
    if not isinstance(fingerprint, str):
        raise EmbeddingRetrievalError(
            "text encoder compatibility_fingerprint must be a SHA-256 string"
        )
    _require_sha256(fingerprint, "encoder compatibility_fingerprint")
    return fingerprint


def _model_artifact_rows(
    model_path: Path,
    *,
    require_pinned_weights: bool,
) -> list[dict[str, object]]:
    if not model_path.is_dir():
        raise EmbeddingRetrievalError(
            f"local embedding model directory does not exist: {model_path}"
        )

    paths = sorted(
        (
            path
            for path in model_path.rglob("*")
            if path.is_file() and _is_encoder_identity_file(path.relative_to(model_path))
        ),
        key=lambda path: path.relative_to(model_path).as_posix(),
    )
    if not paths:
        raise EmbeddingRetrievalError(
            f"local embedding model has no identity files: {model_path}"
        )
    if not (model_path / "config.json").is_file():
        raise EmbeddingRetrievalError(
            f"local embedding model is missing config.json: {model_path}"
        )
    if not any(_is_weight_file(path) for path in paths):
        raise EmbeddingRetrievalError(
            f"local embedding model has no local PyTorch weight file: {model_path}"
        )
    if not any(_is_tokenizer_identity_file(path) for path in paths):
        raise EmbeddingRetrievalError(
            f"local embedding model has no tokenizer identity file: {model_path}"
        )

    rows = [
        {
            "path": path.relative_to(model_path).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in paths
    ]
    if require_pinned_weights:
        pinned = next(
            (row for row in rows if row["path"] == "model.safetensors"),
            None,
        )
        if pinned is None:
            raise EmbeddingRetrievalError(
                "the registered embedding model requires model.safetensors"
            )
        if pinned["sha256"] != DEFAULT_EMBEDDING_WEIGHTS_SHA256:
            raise EmbeddingRetrievalError(
                "local model.safetensors does not match the registered pinned "
                "US-015 artifact; refusing to label it with the pinned model_id"
            )
    return rows


def _is_encoder_identity_file(relative_path: Path) -> bool:
    if any(part.startswith(".") for part in relative_path.parts):
        return False
    name = relative_path.name.casefold()
    suffix = relative_path.suffix.casefold()
    return (
        suffix in {".json", ".safetensors", ".bin", ".model", ".txt", ".vocab"}
        or name in {"merges", "vocab"}
    )


def _is_weight_file(path: Path) -> bool:
    name = path.name.casefold()
    return path.suffix.casefold() == ".safetensors" or (
        path.suffix.casefold() == ".bin"
        and (name.startswith("pytorch_model") or name.startswith("model"))
    )


def _is_tokenizer_identity_file(path: Path) -> bool:
    name = path.name.casefold()
    return (
        name.startswith("tokenizer")
        or name.startswith("vocab")
        or name.startswith("merges")
        or name.startswith("sentencepiece")
        or name.startswith("unigram")
        or name in {"added_tokens.json", "special_tokens_map.json"}
    )


def _canonical_sha256(payload: object) -> str:
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: str, field: str) -> None:
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise EmbeddingRetrievalError(f"{field} must be a lowercase SHA-256 digest")


def _ordered_unique_entries(index: TerminologyIndex) -> tuple[IndexedName, ...]:
    unique: dict[tuple[str, str, str, str, str], IndexedName] = {}
    for entries in index.entries_by_normalized_text.values():
        for entry in entries:
            if entry.terminology != index.terminology:
                raise EmbeddingRetrievalError(
                    f"{index.terminology} index contains {entry.terminology} entry {entry.code}"
                )
            key = (
                entry.code,
                entry.normalized_text,
                entry.kind,
                entry.text,
                entry.provenance,
            )
            unique[key] = entry
    if not unique:
        raise EmbeddingRetrievalError(
            f"{index.terminology} terminology index has no names to encode"
        )
    return tuple(
        sorted(
            unique.values(),
            key=lambda entry: (
                entry.code,
                _KIND_ORDER.get(entry.kind, len(_KIND_ORDER)),
                entry.normalized_text,
                entry.text,
                entry.provenance,
            ),
        )
    )


def _normalized_vectors(
    raw_vectors: np.ndarray,
    *,
    expected_rows: int,
    context: str,
) -> np.ndarray:
    vectors = np.asarray(raw_vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != expected_rows or vectors.shape[1] == 0:
        raise EmbeddingRetrievalError(
            f"{context} returned shape {vectors.shape}; expected ({expected_rows}, dimension)"
        )
    if not np.isfinite(vectors).all():
        raise EmbeddingRetrievalError(f"{context} returned non-finite vectors")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise EmbeddingRetrievalError(f"{context} returned a zero-length vector")
    return np.asarray(vectors / norms, dtype=np.float32)


def _source_fingerprint(
    codes: Sequence[str],
    texts: Sequence[str],
    normalized_texts: Sequence[str],
    kinds: Sequence[str],
    provenances: Sequence[str],
) -> str:
    rows = list(zip(codes, texts, normalized_texts, kinds, provenances))
    serialized = json.dumps(
        rows,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _scalar_string(array: np.ndarray, field: str) -> str:
    if array.shape != ():
        raise EmbeddingRetrievalError(f"embedding index {field} must be a scalar")
    return str(array.item())


def _string_tuple(array: np.ndarray, field: str) -> tuple[str, ...]:
    if array.ndim != 1 or array.dtype.kind not in {"U", "S"}:
        raise EmbeddingRetrievalError(
            f"embedding index {field} must be a one-dimensional string array"
        )
    return tuple(str(value) for value in array.tolist())


def _hit_sort_key(hit: EmbeddingHit) -> tuple[float, str, str, int, str]:
    return (
        -hit.score,
        hit.code,
        hit.text,
        _KIND_ORDER.get(hit.kind, len(_KIND_ORDER)),
        hit.provenance,
    )


def _require_supported_terminology(terminology: str) -> None:
    if terminology not in SUPPORTED_TERMINOLOGIES:
        raise EmbeddingRetrievalError(
            f"unsupported embedding terminology {terminology!r}; "
            f"expected one of {SUPPORTED_TERMINOLOGIES}"
        )
