"""Shared fixed-protocol validation, cosine ranking, and protocol sidecars."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import torch

if TYPE_CHECKING:
    from modules.evaluate.src.config import EvaluationConfig

EC_METRIC_NAMES = ("ec_accuracy",)
GO_METRIC_NAMES = ("fmax_bp", "fmax_cc", "fmax_mf")
PROTOCOL_METRICS: dict[str, frozenset[str]] = {
    "ec": frozenset(EC_METRIC_NAMES),
    "go": frozenset(GO_METRIC_NAMES),
}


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


def load_homology(
    path: str | Path, query_count: int, gallery_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = pl.read_parquet(path)
    if frame.columns != ["query_index", "target_index", "identity"]:
        raise ValueError(f"Invalid homology table in {path}")
    query = frame["query_index"].to_numpy().astype(np.int64, copy=False)
    target = frame["target_index"].to_numpy().astype(np.int64, copy=False)
    identity = frame["identity"].to_numpy().astype(np.float32, copy=False)
    if (
        len(query) != len(target)
        or len(query) != len(identity)
        or np.any(query < 0)
        or np.any(query >= query_count)
        or np.any(target < 0)
        or np.any(target >= gallery_count)
        or not np.all(np.diff(query) >= 0)
        or not np.all(np.isfinite(identity))
        or np.any((identity < 0) | (identity > 1))
    ):
        raise ValueError(f"Invalid homology table in {path}")
    return query, target, identity


def excluded_targets(
    homology: tuple[np.ndarray, np.ndarray, np.ndarray],
    row: int,
    threshold: float,
) -> np.ndarray:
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


def validate_retrieval_dataset_config(
    task_name: str, target_type: str, label_format: str, dataset_name: str
) -> None:
    if target_type != "categorical":
        raise ValueError(
            f"task_type='{task_name}' is incompatible with dataset '{dataset_name}': "
            f"expected target_type='categorical', got '{target_type}'."
        )
    if label_format != "retrieval_labels":
        raise ValueError(
            f"task_type='{task_name}' is incompatible with dataset '{dataset_name}': "
            f"expected label_format='retrieval_labels', got '{label_format}'."
        )


def validate_retrieval_pipeline(*, num_processes: int) -> None:
    if num_processes != 1:
        raise ValueError("Retrieval evaluation requires a single process")


def validate_retrieval_config(config: EvaluationConfig) -> None:
    task_name = "retrieval"
    steps = config.steps
    tune = steps.tune
    if config.workspace.task_type != task_name:
        raise ValueError(f"Fixed protocol mismatch: expected {task_name}")
    validate_retrieval_dataset_config(
        task_name,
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
    if steps.score.metrics is not None and frozenset(steps.score.metrics) not in (
        PROTOCOL_METRICS["ec"],
        PROTOCOL_METRICS["go"],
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
    if steps.prepare.packed:
        raise ValueError(f"{task_name} does not support packed batches")
    if any(steps.prepare.random_truncate_by_split.values()):
        raise ValueError(f"{task_name} requires deterministic truncation")
    split = steps.prepare.split.model_dump()
    if split not in (
        {
            "name": "default",
            "train": "train",
            "validation": "validation",
            "test": "test",
            "refit_additional_splits": [],
        },
        {
            "name": "default",
            "train": "gallery",
            "validation": "validation",
            "test": "test",
            "refit_additional_splits": [],
        },
    ):
        raise ValueError(f"{task_name} requires unchanged fixed benchmark splits")
    if steps.prepare.embedding_cache.enabled is False:
        raise ValueError(f"{task_name} requires frozen sequence embeddings")
    if steps.prepare.embedding_cache.pooling != "mean":
        raise ValueError(f"{task_name} requires mean-pooled embeddings")
    if steps.prepare.embedding_cache.layers not in (None, [-1]):
        raise ValueError(f"{task_name} requires final-layer ([-1]) embeddings")
    if steps.prepare.embedding_cache.dtype != "float32":
        raise ValueError(f"{task_name} requires float32 embeddings")
    if steps.prepare.embedding_cache.autocast_dtype != "float32":
        raise ValueError(f"{task_name} requires float32 autocast_dtype")
    if steps.prepare.embedding_cache.normalize_before_pooling:
        raise ValueError(
            f"{task_name} L2-normalizes final pooled embeddings, not token states"
        )


def _protocol_files(protocol: str) -> list[str]:
    files = ["validation_homology.parquet", "test_homology.parquet"]
    if protocol == "go":
        files.append("scoring_inputs.json.gz")
    return files


def resolve_protocol_dir(
    source: str | Path,
    *,
    config_name: str | None = None,
    revision: str | None = None,
) -> Path:
    """Resolve local protocol sidecars, downloading Hub sidecars when needed."""
    path = Path(source).expanduser()
    if path.is_dir():
        candidates = [path / "protocol"]
        if config_name is not None:
            candidates.append(path / config_name / "protocol")
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        raise FileNotFoundError(f"No protocol directory found under {path}")

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face Hub protocol sidecars require huggingface_hub"
        ) from exc

    kwargs = {"repo_id": str(source), "repo_type": "dataset"}
    if revision is not None:
        kwargs["revision"] = revision
    prefixes: list[str] = []
    if config_name is not None:
        prefixes.append(f"{config_name}/protocol")
    prefixes.append("protocol")
    for prefix in prefixes:
        try:
            manifest_path = hf_hub_download(
                filename=f"{prefix}/manifest.json",
                **kwargs,
            )
        except Exception as exc:
            from huggingface_hub.errors import EntryNotFoundError

            if not isinstance(exc, EntryNotFoundError):
                raise
            continue
        protocol_dir = Path(manifest_path).parent
        manifest = json.loads(Path(manifest_path).read_text())
        protocol = manifest.get("task")
        if protocol not in PROTOCOL_METRICS:
            raise ValueError(
                f"Unknown retrieval protocol '{protocol}' in {protocol_dir}"
            )
        # Pin subsequent files to the revision resolved for the manifest.
        snapshot = next(
            (
                parent.name
                for parent in protocol_dir.parents
                if parent.parent.name == "snapshots"
            ),
            None,
        )
        pinned = {**kwargs, "revision": snapshot or revision}
        for filename in _protocol_files(protocol):
            hf_hub_download(filename=f"{prefix}/{filename}", **pinned)
        return protocol_dir
    raise FileNotFoundError(
        f"Could not download protocol/manifest.json for dataset '{source}'"
    )


def load_protocol(protocol_dir: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads((protocol_dir / "manifest.json").read_text())
    protocol = manifest.get("task")
    if protocol not in PROTOCOL_METRICS:
        raise ValueError(f"Unknown retrieval protocol '{protocol}' in {protocol_dir}")
    for filename in _protocol_files(protocol):
        expected = manifest["files"][filename]
        digest = hashlib.sha256()
        with (protocol_dir / filename).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Protocol checksum mismatch: {protocol_dir / filename}")
    return manifest
