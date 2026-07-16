"""Verify US-015 per-terminology embedding thresholds on internal dev only."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinical_nlp.assertions import RuleBasedAssertionPredictor  # noqa: E402
from clinical_nlp.extraction import build_default_extractor  # noqa: E402
from clinical_nlp.extraction.metrics import load_gold_records  # noqa: E402
from clinical_nlp.linking import (  # noqa: E402
    CandidateSetLinker,
    TransformerTextEncoder,
    evaluate_candidate_linking,
    load_embedding_indexes,
)
from clinical_nlp.linking.candidate_set import (  # noqa: E402
    DEFAULT_TYPE_CONFIGS,
    DIAGNOSIS,
    MEDICATION,
)
from scripts.verify.eval_candidate_linking import (  # noqa: E402
    _base_entities_by_id,
    _link_records,
    _official_candidates_report,
)


THRESHOLDS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check configured embedding thresholds against a dev-only sweep."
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
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)

    records = load_gold_records(args.root, splits=("dev",))
    base_entities = _base_entities_by_id(
        records,
        build_default_extractor(
            training_root=args.root,
            terminology_root=args.terminology_root,
        ),
        RuleBasedAssertionPredictor(),
    )
    embedding_indexes = load_embedding_indexes(args.embedding_index_root)
    encoder = TransformerTextEncoder(args.embedding_model_path, device=args.device)

    sweeps: dict[str, Any] = {}
    passed = True
    for entity_type, terminology in ((DIAGNOSIS, "icd10"), (MEDICATION, "rxnorm")):
        configured = DEFAULT_TYPE_CONFIGS[entity_type].embedding_threshold
        assert configured is not None
        rows: list[dict[str, Any]] = []
        for threshold in THRESHOLDS:
            configs = dict(DEFAULT_TYPE_CONFIGS)
            configs[entity_type] = replace(
                configs[entity_type],
                embedding_threshold=threshold,
            )
            linker = CandidateSetLinker(
                configs=configs,
                method="embedding",
                embedding_indexes=embedding_indexes,
                embedding_encoder=encoder,
            )
            predictions, retrieval_pools = _link_records(records, base_entities, linker)
            if linker.fallback_reasons:
                raise RuntimeError(
                    f"implicit alias fallback during threshold sweep: {linker.fallback_reasons}"
                )
            diagnostics = evaluate_candidate_linking(
                records,
                predictions,
                retrieval_pools,
            )["per_terminology"][terminology]
            official = _official_candidates_report(records, predictions)["per_type"][
                entity_type
            ]
            rows.append(
                {
                    "threshold": threshold,
                    "candidates_score": official["candidates_score"],
                    "candidate_set_jaccard": diagnostics["candidate_set_jaccard"],
                    "retrieval_pool_recall": diagnostics["retrieval_pool_recall"],
                }
            )

        selected = select_threshold(rows, preferred=configured)
        configured_is_optimal = selected == configured
        passed = passed and configured_is_optimal
        sweeps[terminology] = {
            "configured_threshold": configured,
            "selected_threshold": selected,
            "configured_is_optimal": configured_is_optimal,
            "rows": rows,
        }

    print(
        json.dumps(
            {
                "schema_version": "clinical-nlp-embedding-threshold-sweep-v1",
                "status": "ok" if passed else "configured_threshold_not_optimal",
                "split": "dev",
                "official_test_usage": "forbidden",
                "selection_policy": "maximize per-type candidates_score; prefer configured threshold on ties",
                "sweeps": sweeps,
            },
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if passed else 1


def select_threshold(rows: list[dict[str, Any]], *, preferred: float) -> float:
    """Select maximum score, retaining the configured threshold on a tie."""

    if not rows:
        raise ValueError("threshold sweep requires at least one row")
    best_score = max(float(row["candidates_score"]) for row in rows)
    tied = [
        float(row["threshold"])
        for row in rows
        if abs(float(row["candidates_score"]) - best_score) <= 1e-12
    ]
    return preferred if preferred in tied else min(tied)


if __name__ == "__main__":
    raise SystemExit(main())
