"""Fixed-protocol nearest-neighbor retrieval task (EC and GO benchmarks)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from modules.evaluate.src.tasks.retrieval_protocol import (
    EC_METRIC_NAMES,
    GO_METRIC_NAMES,
    validate_retrieval_config,
    validate_retrieval_dataset_config,
)

if TYPE_CHECKING:
    from modules.evaluate.src.config import EvaluationConfig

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


def validate_dataset_config(
    target_type: str, label_format: str, dataset_name: str
) -> None:
    validate_retrieval_dataset_config(name, target_type, label_format, dataset_name)


def validate_config(config: EvaluationConfig) -> None:
    validate_retrieval_config(config)
