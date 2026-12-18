"""Fixed-protocol GO nearest-neighbor retrieval and CAFA5 Fmax."""

from __future__ import annotations

import gzip
import heapq
import json
from collections.abc import Iterable, Iterator, Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from modules.evaluate.src.tasks.retrieval_protocol import (
    excluded_targets,
    rank_cosine,
    validate_retrieval_config,
    validate_retrieval_dataset_config,
)

if TYPE_CHECKING:
    from modules.evaluate.src.config import EvaluationConfig

name = "retrieval_go"
fixed_protocol = True
uses_predictor_identity = False
dataset_baselines: frozenset[str] = frozenset()
default_metric_names = ("BP", "CC", "MF")

GO_ASPECTS = {
    "biological_process": "BP",
    "cellular_component": "CC",
    "molecular_function": "MF",
}
THRESHOLDS = np.arange(0.01, 1.0, 0.01)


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


def load_scoring_inputs(path: str | Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        inputs = json.load(handle)
    if inputs.get("version") != 1 or "aspects" not in inputs:
        raise ValueError(f"Invalid GO scoring inputs in {path}")
    return inputs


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
                yield query_ids[query], scoring_inputs["aspects"][namespace]["terms"][
                    index
                ], predictions[(namespace, index)]
            query += 1


def fill_ancestors(
    scores: dict[int, float], parents: list[list[int]]
) -> dict[int, float]:
    explicit = set(scores)
    propagated = dict(scores)
    pending = list(scores)
    heapq.heapify(pending)
    while pending:
        child = heapq.heappop(pending)
        for parent in parents[child]:
            if parent in explicit:
                continue
            if parent not in propagated:
                heapq.heappush(pending, parent)
            propagated[parent] = max(propagated.get(parent, 0.0), propagated[child])
    return propagated


def score_curves(
    predictions: Iterable[tuple[str, str, float]],
    aspects: dict[str, Any],
    split: str,
) -> dict[str, dict[str, Any]]:
    terms: dict[str, tuple[str, tuple[int, ...]]] = {}
    for namespace, data in aspects.items():
        for index, term in enumerate(data["terms"]):
            terms[term] = (namespace, (index,))
        for alias, indices in data["aliases"].items():
            terms[alias] = (namespace, tuple(indices))
    scores: dict[str, dict[str, dict[int, float]]] = {
        namespace: {} for namespace in aspects
    }
    for protein, term, confidence in predictions:
        if confidence <= 0 or term not in terms:
            continue
        namespace, indices = terms[term]
        if protein in aspects[namespace][split]:
            protein_scores = scores[namespace].setdefault(protein, {})
            for index in indices:
                protein_scores[index] = max(protein_scores.get(index, 0.0), confidence)

    curves = {}
    for namespace, data in aspects.items():
        proteins = data[split]
        bins = len(THRESHOLDS) + 1
        predicted = np.zeros((len(proteins), bins), dtype=np.float64)
        true_positive = np.zeros_like(predicted)
        n_truth = np.empty(len(proteins), dtype=np.int64)
        eligible = set(data["scored_terms"])
        for row, (protein, protein_annotations) in enumerate(proteins.items()):
            truth = set(protein_annotations["truth"])
            n_truth[row] = len(truth)
            if protein not in scores[namespace]:
                continue
            excluded = set(protein_annotations["excluded"])
            filled = fill_ancestors(scores[namespace][protein], data["parents"])
            retained = [
                (index, value)
                for index, value in filled.items()
                if index in eligible and index not in excluded
            ]
            levels = np.searchsorted(
                THRESHOLDS,
                [value for _, value in retained],
                side="right",
            )
            matches = np.array([index in truth for index, _ in retained], dtype=bool)
            predicted[row] = np.bincount(levels, minlength=bins)
            true_positive[row] = np.bincount(levels[matches], minlength=bins)
        predicted = predicted[:, :0:-1].cumsum(axis=1)[:, ::-1]
        true_positive = true_positive[:, :0:-1].cumsum(axis=1)[:, ::-1]
        precision = np.divide(
            true_positive,
            predicted,
            out=np.zeros_like(predicted),
            where=predicted > 0,
        )
        recall = np.divide(
            true_positive,
            n_truth[:, None],
            out=np.zeros_like(predicted),
            where=n_truth[:, None] > 0,
        )
        n_predicted = (predicted > 0).sum(axis=0)
        precision = np.divide(
            precision.T.copy().sum(axis=1),
            n_predicted,
            out=np.zeros(len(THRESHOLDS)),
            where=n_predicted > 0,
        )
        n_evaluable = np.count_nonzero(n_truth)
        recall = recall.T.copy().sum(axis=1) / max(1, n_evaluable)
        f = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros(len(THRESHOLDS)),
            where=(precision + recall) > 0,
        )
        curves[namespace] = {
            "precision": precision,
            "recall": recall,
            "f": f,
            "n_predicted": n_predicted,
            "n_evaluable": n_evaluable,
        }
    return curves


def score_fmax(
    predictions: Iterable[tuple[str, str, float]],
    aspects: dict[str, Any],
    split: str,
) -> dict[str, float | None]:
    curves = score_curves(predictions, aspects, split)
    fmax: dict[str, float | None] = dict.fromkeys(GO_ASPECTS.values())
    for namespace, curve in curves.items():
        covered = curve["n_predicted"] > 0
        if covered.any():
            fmax[GO_ASPECTS[namespace]] = float(curve["f"][covered].max())
    return fmax


def evaluate_go(
    vectors: torch.Tensor,
    query_ids: list[str],
    query_rows: np.ndarray,
    gallery_rows: np.ndarray,
    gallery_labels: list[list[str]],
    homology: tuple[np.ndarray, np.ndarray, np.ndarray],
    scoring_inputs: dict[str, Any],
    *,
    split: str,
    k: int = 3,
    identity: float = 0.3,
) -> dict[str, float | None]:
    """Synthetic/entry-point-friendly GO reference scoring."""
    predictions = go_predictions(
        vectors,
        query_ids,
        query_rows,
        gallery_rows,
        gallery_labels,
        homology,
        scoring_inputs,
        k=k,
        identity=identity,
    )
    return score_fmax(predictions, scoring_inputs["aspects"], split)
