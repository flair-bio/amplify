"""EC accuracy and GO Fmax for the fixed retrieval protocols."""

from __future__ import annotations

import heapq
from collections.abc import Iterable
from typing import Any

import numpy as np

GO_ASPECTS = {
    "biological_process": "fmax_bp",
    "cellular_component": "fmax_cc",
    "molecular_function": "fmax_mf",
}
THRESHOLDS = np.arange(0.01, 1.0, 0.01)


def ec_accuracy(
    predictions: Iterable[tuple[str | None, bool | None]],
) -> dict[str, Any]:
    correct = [value for _, value in predictions if value is not None]
    return {
        "accuracy": float(np.mean(correct, dtype=np.float32)) if correct else None,
        "scored_queries": len(correct),
    }


def fill_ancestors(
    scores: dict[int, float], parents: list[list[int]]
) -> dict[int, float]:
    """Propagate scores to GO ancestors without replacing explicit predictions."""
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
    """Calculate protein-centric precision and recall at each CAFA threshold."""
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
