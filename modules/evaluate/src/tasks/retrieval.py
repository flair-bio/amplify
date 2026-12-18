"""Fixed-protocol EC and GO retrieval, including ranking and scoring."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from modules.evaluate.src.config import EvaluationConfig

EC_METRIC_NAMES = ("ec_accuracy",)
GO_METRIC_NAMES = ("fmax_bp", "fmax_cc", "fmax_mf")
PROTOCOL_METRICS: dict[str, frozenset[str]] = {
    "ec": frozenset(EC_METRIC_NAMES),
    "go": frozenset(GO_METRIC_NAMES),
}
name = "retrieval"
fixed_protocol = True
uses_predictor_identity = False
dataset_baselines: frozenset[str] = frozenset()
default_metric_names = (*EC_METRIC_NAMES, *GO_METRIC_NAMES)


def default_metrics() -> list[str]:
    return list(default_metric_names)


def validate_metric_names(metric_names: Sequence[str]) -> None:
    unknown = sorted(set(metric_names) - set(default_metric_names))
    if unknown:
        raise KeyError(
            f"Unknown metric(s) {unknown} for task_type='{name}'. "
            f"Available metrics: {sorted(default_metric_names)}."
        )


def validate_protocol_metrics(protocol: str, metric_names: list[str] | None) -> None:
    expected_metrics = PROTOCOL_METRICS[protocol]
    if metric_names is not None and frozenset(metric_names) != expected_metrics:
        raise ValueError(
            f"Retrieval protocol '{protocol}' reports fixed metrics {sorted(expected_metrics)}"
        )


def validate_dataset_config(
    target_type: str, label_format: str, dataset_name: str
) -> None:
    if target_type != "categorical":
        raise ValueError(
            f"task_type='{name}' is incompatible with dataset '{dataset_name}': "
            f"expected target_type='categorical', got '{target_type}'."
        )
    if label_format != "retrieval_labels":
        raise ValueError(
            f"task_type='{name}' is incompatible with dataset '{dataset_name}': "
            f"expected label_format='retrieval_labels', got '{label_format}'."
        )


def validate_retrieval_pipeline(*, num_processes: int) -> None:
    if num_processes != 1:
        raise ValueError("Retrieval evaluation requires a single process")


def validate_config(config: EvaluationConfig) -> None:
    task_name = name
    steps = config.steps
    prepare = steps.prepare
    tune = steps.tune
    if config.workspace.task_type != task_name:
        raise ValueError(f"Fixed protocol mismatch: expected {task_name}")
    validate_dataset_config(
        config.workspace.target_type,
        config.workspace.label_format,
        config.workspace.dataset_name,
    )
    if config.external_test_sets or steps.layerwise.enabled:
        raise ValueError(
            f"{task_name} requires fixed benchmark splits without external tests or layerwise probes"
        )
    if steps.mode != "evaluate_as_is":
        raise ValueError(f"{task_name} is a fixed retrieval protocol; no probe fitting")
    if steps.predict.controls:
        raise ValueError(f"{task_name} does not support model controls")
    if steps.predict.baselines:
        raise ValueError(f"{task_name} does not support inline baselines")
    if steps.predict.collect_probabilities:
        raise ValueError(f"{task_name} does not collect probabilities")
    if steps.predict.test_subsets:
        raise ValueError(f"{task_name} does not support test_subsets")
    if steps.score.bootstrap_enabled:
        raise ValueError(f"{task_name} does not support bootstrap resampling")
    if (
        steps.score.metrics is not None
        and frozenset(steps.score.metrics) not in PROTOCOL_METRICS.values()
    ):
        raise ValueError(
            f"{task_name} reports fixed protocol metrics: "
            f"{sorted(EC_METRIC_NAMES)} (EC) or {sorted(GO_METRIC_NAMES)} (GO)"
        )
    if tune.hyperparameter_search.enabled or tune.refit_on_train_validation:
        raise ValueError(f"{task_name} does not fit or tune a probe")
    if tune.variance_seeds:
        raise ValueError(f"{task_name} does not run seed-variance sweeps")
    if tune.head.hyperparameters or tune.head.search_space:
        raise ValueError(f"{task_name} has no trainable predictor hyperparameters")
    if prepare.packed:
        raise ValueError(f"{task_name} does not support packed batches")
    if any(prepare.random_truncate_by_split.values()):
        raise ValueError(f"{task_name} requires deterministic truncation")
    split = prepare.split
    if split.train not in {"train", "gallery"} or split.model_dump(
        exclude={"train"}
    ) != {
        "name": "default",
        "validation": "validation",
        "test": "test",
        "refit_additional_splits": [],
    }:
        raise ValueError(f"{task_name} requires unchanged fixed benchmark splits")
    cache = prepare.embedding_cache
    if cache.enabled is False:
        raise ValueError(f"{task_name} requires frozen sequence embeddings")
    if cache.pooling != "mean":
        raise ValueError(f"{task_name} requires mean-pooled embeddings")
    if cache.layers not in (None, [-1]):
        raise ValueError(f"{task_name} requires final-layer ([-1]) embeddings")
    if cache.dtype != "float32":
        raise ValueError(f"{task_name} requires float32 embeddings")
    if cache.autocast_dtype != "float32":
        raise ValueError(f"{task_name} requires float32 autocast_dtype")
    if cache.normalize_before_pooling:
        raise ValueError(
            f"{task_name} L2-normalizes final pooled embeddings, not token states"
        )


def normalize_embeddings(vectors: torch.Tensor) -> torch.Tensor:
    vectors = torch.as_tensor(vectors, dtype=torch.float32)
    if vectors.ndim != 2 or vectors.shape[1] == 0:
        raise ValueError("Expected embeddings with shape [N, D]")
    if not torch.all(torch.isfinite(vectors)):
        raise ValueError("Embeddings must contain only finite float32 values")
    norms = vectors.norm(dim=1, keepdim=True)
    if not torch.all(torch.isfinite(norms) & (norms > 0)):
        raise ValueError("Every embedding must be finite and nonzero")
    return vectors / norms


def excluded_targets(
    homology: tuple[np.ndarray, np.ndarray, np.ndarray],
    row: int,
    threshold: float,
) -> np.ndarray:
    """Return gallery positions above the identity cutoff for one query."""
    query, target, identity = homology
    start = np.searchsorted(query, row, side="left")
    stop = np.searchsorted(query, row, side="right")
    return target[start:stop][identity[start:stop] >= threshold]


@torch.no_grad()
def rank_cosine(
    vectors: torch.Tensor,
    query_rows: np.ndarray | list[int] | torch.Tensor,
    gallery_rows: np.ndarray | list[int] | torch.Tensor | None = None,
    homology: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    threshold: float = 0.3,
    *,
    exclude_self: bool = False,
) -> Iterator[tuple[np.ndarray, torch.Tensor]]:
    """Yield (indices, distances) in reference float32 cosine ranking order.

    When ``homology`` is supplied, homologous targets are masked out before
    taking top-1000 (EC protocol). Pass ``homology=None`` to filter after
    top-1000 (GO protocol).
    """
    vectors = normalize_embeddings(vectors)
    query_rows = torch.as_tensor(query_rows, dtype=torch.long, device=vectors.device)
    if gallery_rows is None:
        gallery = vectors
        gallery_rows_t = torch.arange(
            len(vectors), dtype=torch.long, device=vectors.device
        )
    else:
        gallery_rows_t = torch.as_tensor(
            gallery_rows, dtype=torch.long, device=vectors.device
        )
        gallery = vectors[gallery_rows_t]

    self_positions = None
    if exclude_self:
        self_positions = {
            int(row): index for index, row in enumerate(gallery_rows_t.cpu().tolist())
        }
    for start in range(0, len(query_rows), 32):
        query_batch = query_rows[start : start + 32]
        similarity = vectors[query_batch] @ gallery.T
        if self_positions is not None or homology is not None:
            for local, query_index in enumerate(range(start, start + len(query_batch))):
                if self_positions is not None:
                    position = self_positions.get(int(query_rows[query_index]))
                    if position is not None:
                        similarity[local, position] = -torch.inf
                if homology is not None:
                    excluded = excluded_targets(homology, query_index, threshold)
                    if len(excluded):
                        similarity[
                            local,
                            torch.as_tensor(
                                excluded, dtype=torch.long, device=vectors.device
                            ),
                        ] = -torch.inf
        values, indices = similarity.topk(min(1000, len(gallery)), dim=1)
        indices[~torch.isfinite(values)] = -1
        distances = (1.0 - values).clamp_(0.0, 2.0)
        yield indices.cpu().numpy(), distances.cpu()


def ec_predictions(
    batches: Iterable[tuple[np.ndarray, torch.Tensor]],
    gallery_labels: list[list[str]],
    query_rows: np.ndarray | list[int],
    k: int,
) -> Iterator[tuple[str | None, bool | None]]:
    """Vote over labelled neighbors and compare the predicted EC code to truth."""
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


@torch.no_grad()
def go_predictions(
    vectors: torch.Tensor,
    query_ids: list[str],
    query_rows: np.ndarray,
    gallery_rows: np.ndarray,
    gallery_labels: list[list[str]],
    homology: tuple[np.ndarray, np.ndarray, np.ndarray],
    scoring_inputs: dict[str, Any],
    *,
    k: int = 3,
    identity: float = 0.3,
) -> Iterator[tuple[str, str, float]]:
    """Transfer distance-weighted GO annotations from non-homologous neighbors."""
    # GO protocol filters homologous neighbours after top-1000 ranking.
    batches = rank_cosine(vectors, query_rows, gallery_rows)
    parents_by_aspect = {
        namespace: data["parents"]
        for namespace, data in scoring_inputs["aspects"].items()
    }
    terms = {}
    for namespace, data in scoring_inputs["aspects"].items():
        for index, term in enumerate(data["terms"]):
            terms[term] = (namespace, index)
        for alias, indices in data["aliases"].items():
            if len(indices) == 1:
                terms[alias] = (namespace, indices[0])
    annotations = [
        [terms[term] for term in labels if term in terms] for labels in gallery_labels
    ]

    @cache
    def ancestors(namespace: str, term_index: int) -> frozenset[int]:
        parents = set(parents_by_aspect[namespace][term_index])
        expanded: set[int] = set(parents)
        for parent in parents:
            expanded.update(ancestors(namespace, parent))
        return frozenset(expanded)

    query = 0
    for indices, distances in batches:
        reliability = (0.5 / (0.5 + distances)).numpy()
        for neighbours, scores in zip(indices, reliability, strict=True):
            excluded = excluded_targets(homology, query, identity)
            positions = np.flatnonzero(
                (neighbours >= 0) & ~np.isin(neighbours, excluded)
            )[:k]
            if len(positions) < k:
                raise ValueError(
                    f"Too few retained GO neighbours for {query_ids[query]}"
                )
            totals: dict[tuple[str, int], float] = {}
            for position in positions:
                neighbour = int(neighbours[position])
                for term in annotations[neighbour]:
                    totals[term] = totals.get(term, 0.0) + float(scores[position])
            predictions = {
                term: round(score / len(positions), 2) for term, score in totals.items()
            }
            positive = {term for term, score in predictions.items() if score > 0}
            parents = {
                (namespace, parent)
                for namespace, index in positive
                for parent in ancestors(namespace, index)
            }
            specific = positive - parents
            for namespace, index in sorted(
                specific, key=lambda x: scoring_inputs["aspects"][x[0]]["terms"][x[1]]
            ):
                yield (
                    query_ids[query],
                    scoring_inputs["aspects"][namespace]["terms"][index],
                    predictions[(namespace, index)],
                )
            query += 1
