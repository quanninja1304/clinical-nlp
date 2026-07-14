"""Benchmark US-017 reranking with the neural pipeline models co-resident."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.extraction.metrics import load_gold_records  # noqa: E402
from clinical_nlp.extraction.neural import load_local_ner_components  # noqa: E402
from clinical_nlp.linking import (  # noqa: E402
    COMBINED_METHOD,
    CandidateSetLinker,
    TransformerTextEncoder,
    load_embedding_indexes,
)
from clinical_nlp.linking.candidate_set import DIAGNOSIS, MEDICATION  # noqa: E402
from clinical_nlp.linking.cross_encoder import (  # noqa: E402
    DEFAULT_CROSS_ENCODER_MODEL_PATH,
    LocalCrossEncoderScorer,
    build_pair_examples,
)
from clinical_nlp.terminology import build_default_terminology_indexes  # noqa: E402


class BenchmarkSetupError(RuntimeError):
    """Raised when the requested real benchmark cannot be exercised."""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure cross-encoder latency and full neural-model co-residency."
    )
    parser.add_argument("--root", default="data/training")
    parser.add_argument("--terminology-root", default="data/terminology/minimal")
    parser.add_argument(
        "--embedding-model-path",
        default="models/us015-multilingual-embedding/model",
    )
    parser.add_argument(
        "--embedding-index-root",
        default="models/us015-multilingual-embedding/indexes",
    )
    parser.add_argument(
        "--cross-encoder-model-path",
        default=str(DEFAULT_CROSS_ENCODER_MODEL_PATH),
    )
    parser.add_argument(
        "--ner-model-path",
        default="models/us013-neural-ner/checkpoint-final",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--measured-runs", type=int, default=20)
    args = parser.parse_args(argv)

    if args.batch_size < 1 or args.warmup_runs < 1 or args.measured_runs < 1:
        parser.error("batch size and run counts must be positive")

    try:
        report = _benchmark(args)
    except (BenchmarkSetupError, OSError, RuntimeError, ValueError) as error:
        payload = {
            "status": "error",
            "error": {
                "code": "us017_benchmark_unavailable",
                "message": f"{type(error).__name__}: {error}",
            },
        }
        print(json.dumps(payload, ensure_ascii=True, sort_keys=True), file=sys.stderr)
        return 2

    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


def _benchmark(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch
    except ImportError as error:
        raise BenchmarkSetupError("torch is required") from error
    if args.device == "cuda" and not torch.cuda.is_available():
        raise BenchmarkSetupError("CUDA was requested but is unavailable")

    terminology_indexes = build_default_terminology_indexes(args.terminology_root)
    embedding_indexes = load_embedding_indexes(
        args.embedding_index_root,
        require_all=True,
        terminology_indexes=terminology_indexes,
    )
    embedding_encoder = TransformerTextEncoder(
        args.embedding_model_path,
        device=args.device,
        batch_size=args.batch_size,
    )
    pool_linker = CandidateSetLinker(
        indexes=terminology_indexes,
        method=COMBINED_METHOD,
        embedding_indexes=embedding_indexes,
        embedding_encoder=embedding_encoder,
    )
    scorer = LocalCrossEncoderScorer(
        args.cross_encoder_model_path,
        device=args.device,
        batch_size=args.batch_size,
    )

    if args.device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    records = load_gold_records(args.root, splits=("dev",))
    pairs = []
    linkable_entities = 0
    for record in records:
        raw_text = str(record["text"])
        for entity in record.get("entities", []):
            if entity.get("type") not in {DIAGNOSIS, MEDICATION}:
                continue
            linkable_entities += 1
            pool = pool_linker.retrieval_pool(entity)
            terminology = pool_linker.configs[str(entity["type"])].terminology
            pairs.extend(
                build_pair_examples(
                    raw_text,
                    entity,
                    pool,
                    terminology_indexes[terminology],
                )
            )
    if not pairs:
        raise BenchmarkSetupError("dev data produced no entity-candidate pairs")
    if pool_linker.fallback_reasons:
        raise BenchmarkSetupError(
            f"combined retrieval fell back during benchmark: {pool_linker.fallback_reasons}"
        )

    ner_tokenizer, ner_model, _ = load_local_ner_components(args.ner_model_path)
    ner_model = ner_model.to(args.device).eval()
    representative_text = next(
        str(record["text"]) for record in records if str(record.get("text", ""))
    )
    ner_inputs = ner_tokenizer(
        representative_text,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )
    ner_inputs = {key: value.to(args.device) for key, value in ner_inputs.items()}
    with torch.inference_mode():
        ner_model(**ner_inputs)

    for _ in range(args.warmup_runs):
        scorer.score(pairs)
    _synchronize(torch, args.device)

    latencies_ms: list[float] = []
    reference_scores: tuple[float, ...] | None = None
    deterministic = True
    for _ in range(args.measured_runs):
        _synchronize(torch, args.device)
        started = time.perf_counter()
        scores = scorer.score(pairs)
        _synchronize(torch, args.device)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        if reference_scores is None:
            reference_scores = scores
        elif scores != reference_scores:
            deterministic = False

    elapsed_seconds = sum(latencies_ms) / 1000.0
    avg_pairs_per_document = len(pairs) / max(1, len(records))
    p50_ms = statistics.median(latencies_ms)
    p95_ms = _percentile(latencies_ms, 0.95)
    report: dict[str, Any] = {
        "schema_version": "clinical-nlp-us017-system-benchmark-v1",
        "status": "verified",
        "device": args.device,
        "representative_batch": {
            "documents": len(records),
            "linkable_entities": linkable_entities,
            "entity_candidate_pairs": len(pairs),
            "batch_size": args.batch_size,
            "warmup_runs": args.warmup_runs,
            "measured_runs": args.measured_runs,
        },
        "latency": {
            "p50_ms_per_pair_batch": p50_ms,
            "p95_ms_per_pair_batch": p95_ms,
            "mean_ms_per_pair_batch": statistics.fmean(latencies_ms),
            "pairs_per_second": (len(pairs) * args.measured_runs) / elapsed_seconds,
            "estimated_documents_per_minute_at_dev_pair_density": (
                60_000.0 / (p50_ms / max(1.0, len(pairs) / avg_pairs_per_document))
                if p50_ms > 0
                else math.inf
            ),
            "estimate_note": (
                "documents/minute is extrapolated from the internal dev pair density; "
                "it is not a scored run over public input.zip"
            ),
        },
        "determinism": {
            "identical_scores_across_measured_runs": deterministic,
        },
        "co_resident_models": {
            "us013_ner": {
                "path": args.ner_model_path,
                "parameter_count": sum(
                    int(parameter.numel()) for parameter in ner_model.parameters()
                ),
            },
            "us015_embedding": embedding_encoder.runtime_metadata(),
            "us017_cross_encoder": scorer.runtime_metadata(),
        },
        "oom_occurrences": 0,
        "nvidia_smi": _nvidia_smi_snapshot(),
    }
    if args.device == "cuda":
        report["vram"] = {
            "peak_torch_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_torch_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "current_torch_allocated_bytes": int(torch.cuda.memory_allocated()),
            "device_total_bytes": int(
                torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
            ),
        }
    else:
        report["vram"] = None
    return report


def _synchronize(torch: Any, device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _nvidia_smi_snapshot() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,memory.used",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "command": " ".join(command),
        "returncode": completed.returncode,
        "output": completed.stdout.strip(),
        "error": completed.stderr.strip() or None,
    }


if __name__ == "__main__":
    raise SystemExit(main())
