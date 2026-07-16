"""Build the two local US-015 terminology embedding indexes.

This command never downloads weights. Provision the pinned model once under
``models/us015-multilingual-embedding/model``; the builder then forces the
Transformers stack into offline mode and emits separate ICD-10 and RxNorm
archives plus reproducibility evidence on stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.linking import (  # noqa: E402
    DEFAULT_EMBEDDING_INDEX_DIR,
    DEFAULT_EMBEDDING_MODEL_PATH,
    EMBEDDING_INDEX_FILENAMES,
    TransformerTextEncoder,
    build_embedding_indexes,
)
from clinical_nlp.terminology import (  # noqa: E402
    ICD10,
    RXNORM,
    build_default_terminology_indexes,
)


MAX_MODEL_PARAMETERS = 9_000_000_000


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build deterministic local ICD-10 and RxNorm embedding indexes."
    )
    parser.add_argument(
        "--terminology-root",
        default="data/terminology/minimal",
        help="Local terminology TSV root.",
    )
    parser.add_argument(
        "--model-path",
        default=str(DEFAULT_EMBEDDING_MODEL_PATH),
        help="Local embedding model directory; no hub fallback is attempted.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_EMBEDDING_INDEX_DIR),
        help="Generated index directory (Git-ignored).",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Transformer encoding device.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args(argv)

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.max_length < 1:
        parser.error("--max-length must be at least 1")

    # Belt-and-suspenders guard around AutoModel's local_files_only=True.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    terminology_indexes = build_default_terminology_indexes(args.terminology_root)
    encoder = TransformerTextEncoder(
        args.model_path,
        device=args.device,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )

    torch = _torch_for_device(args.device)
    if torch is not None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()
    built = build_embedding_indexes(
        terminology_indexes,
        encoder,
        args.output_dir,
    )
    if torch is not None:
        torch.cuda.synchronize()
    elapsed_seconds = time.perf_counter() - started

    model = encoder.runtime_metadata()
    parameter_count = int(model["parameter_count"])
    if parameter_count > MAX_MODEL_PARAMETERS:
        raise RuntimeError(
            f"embedding model has {parameter_count} parameters; maximum is "
            f"{MAX_MODEL_PARAMETERS}"
        )

    artifacts: dict[str, Any] = {}
    output_root = Path(args.output_dir)
    for terminology in (ICD10, RXNORM):
        index = built[terminology]
        source = terminology_indexes[terminology]
        path = output_root / EMBEDDING_INDEX_FILENAMES[terminology]
        artifacts[terminology] = {
            "path": path.as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
            "term_count": source.term_count,
            "terminology_entry_count": source.entry_count,
            "embedding_entry_count": index.entry_count,
            "embedding_dimension": index.dimension,
            "source_fingerprint": index.source_fingerprint,
        }

    hardware: dict[str, Any] = {
        "device": args.device,
        "elapsed_seconds": elapsed_seconds,
        "encoded_entries": sum(index.entry_count for index in built.values()),
        "milliseconds_per_entry": (
            elapsed_seconds * 1000
            / sum(index.entry_count for index in built.values())
        ),
    }
    if torch is not None:
        hardware.update(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
                "peak_torch_vram_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_torch_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
        )

    report = {
        "schema_version": "clinical-nlp-embedding-index-build-v1",
        "status": "ok",
        "offline": True,
        "algorithm": "exact_cosine_flat",
        "terminology_root": str(args.terminology_root),
        "output_dir": str(args.output_dir),
        "model": model,
        "hardware": hardware,
        "indexes": artifacts,
    }
    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


def _torch_for_device(device: str) -> Any | None:
    if device != "cuda":
        return None
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA index build requested but torch.cuda is unavailable")
    return torch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
