"""Fixed-protocol EC nearest-neighbor retrieval."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from modules.evaluate.src.tasks.retrieval_protocol import (
    rank_cosine,
    validate_retrieval_config,
    validate_retrieval_dataset_config,
)

if TYPE_CHECKING:
    from modules.evaluate.src.config import EvaluationConfig

name = "retrieval_ec"
fixed_protocol = True
uses_predictor_identity = False
dataset_baselines: frozenset[str] = frozenset()
default_metric_names = ("ec_accuracy",)


def default_metrics() -> list[str]:
    return list(default_metric_names)


def validate_metric_names(metric_names: Sequence[str]) -> None:
    unknown = sorted(set(metric_names) - set(default_metric_names))
    if unknown:
        raise KeyError(
            f"Unknown metric(s) {unknown} for task_type='{name}'. "
            f"Available metrics: {sorted(default_metric_names)}."
        )


def validate_dataset_config(
    target_type: str, label_format: str, dataset_name: str
) -> None:
    validate_retrieval_dataset_config(name, target_type, label_format, dataset_name)


def validate_config(config: EvaluationConfig) -> None:
    validate_retrieval_config(config, task_name=name)


def ec_accuracy(
    batches: Iterable[tuple[np.ndarray, torch.Tensor]],
    gallery_labels: list[list[str]],
    query_rows: np.ndarray | list[int],
    k: int = 3,
) -> dict[str, Any]:
    rows = list(ec_predictions(batches, gallery_labels, query_rows, k))
    correct = [row[1] for row in rows if row[1] is not None]
    return {
        "accuracy": float(np.mean(correct, dtype=np.float32)) if correct else None,
        "scored_queries": len(correct),
    }


def ec_predictions(
    batches: Iterable[tuple[np.ndarray, torch.Tensor]],
    gallery_labels: list[list[str]],
    query_rows: np.ndarray | list[int],
    k: int,
) -> Iterator[tuple[str | None, bool | None]]:
    query_labels = iter(gallery_labels[int(row)] for row in query_rows)
    for indices, _ in batches:
        for neighbours in indices:
            truth = next(query_labels)
            if not truth:
                yield None, None
                continue
            labelled: list[list[str]] = []
            for row in neighbours:
                row = int(row)
                if row >= 0 and gallery_labels[row]:
                    labelled.append(gallery_labels[row])
            labelled = labelled[:k]
            if len(labelled) < k:
                yield None, None
                continue
            votes: defaultdict[str, np.float32] = defaultdict(np.float32)
            for terms in labelled:
                weight = np.float32(1.0 / len(terms))
                for term in terms:
                    votes[term] += weight
            predicted = min(votes, key=lambda term: (-votes[term], term))
            yield predicted, predicted in truth


def evaluate_ec(
    vectors: torch.Tensor,
    gallery_labels: list[list[str]],
    query_rows: np.ndarray,
    gallery_rows: np.ndarray | None = None,
    homology: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    *,
    k: int = 3,
    identity: float = 0.3,
) -> dict[str, Any]:
    """Synthetic/entry-point-friendly EC reference scoring."""
    batches = rank_cosine(
        vectors,
        query_rows,
        gallery_rows,
        homology,
        identity,
        exclude_self=True,
    )
    return ec_accuracy(batches, gallery_labels, query_rows, k)
