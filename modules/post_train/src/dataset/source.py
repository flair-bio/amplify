"""Adapters that expose supported post-training datasets through one interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np

from modules.post_train.src.config import DatasetConfig
from modules.post_train.src.dataset.backbone_pool import (
    VALID_RESIDUES,
    BackbonePool,
    BackboneRecord,
    TrainingClusters,
    load_backbone_pool,
)
from modules.post_train.src.dataset.manifest import (
    PreparedDataset,
    Record,
    load_dataset,
)


@dataclass
class DataSource:
    kind: Literal["precomputed_embeddings", "backbone_pool"]
    train: list[Record] | np.ndarray
    validation: list[Record | BackboneRecord]
    train_count: int
    teacher_dim: int | None
    required_positions: int
    residues: set[str]
    root: Path
    prepared: PreparedDataset | None = None
    pool: BackbonePool | None = None

    def training_records(
        self, indices: np.ndarray | list[int]
    ) -> list[Record | BackboneRecord]:
        if self.pool is not None:
            return self.pool.records(self.train[indices])
        return [self.train[int(index)] for index in indices]

    @property
    def training_clusters(self) -> TrainingClusters | None:
        return self.pool.clusters if self.pool is not None else None

    def training_cluster_ids(
        self, indices: np.ndarray | list[int]
    ) -> list[str] | None:
        if self.pool is not None:
            if self.pool.clusters is None:
                return None
            return self.pool.clusters.cluster_ids_for_indices(indices)
        records = [self.train[int(index)] for index in indices]
        if any(record.cluster_id is None for record in records):
            return None
        return [str(record.cluster_id) for record in records]

    @property
    def manifest_path(self) -> Path:
        if self.pool is not None:
            return self.pool.manifest_path
        assert self.prepared is not None
        return self.prepared.manifest

    @property
    def hub_revision(self) -> str | None:
        return self.prepared.hub_revision if self.prepared is not None else None

    @property
    def metadata(self) -> dict[str, Any]:
        if self.pool is None:
            assert self.prepared is not None
            return self.prepared.metadata
        metadata: dict[str, Any] = {
            "kind": "validated_backbone_pool",
            "split_counts": self.pool.split_counts,
            "eligible_training_records": self.pool.train_count,
            "fixed_validation_records": len(self.pool.validation),
        }
        if self.pool.ablation_metadata is not None:
            metadata["ablation_metadata"] = self.pool.ablation_metadata
        return metadata

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def load_data_source(
    config: DatasetConfig, *, require_clusters: bool = False
) -> DataSource:
    if config.kind == "backbone_pool":
        pool = load_backbone_pool(
            config.path,
            require_clusters=require_clusters,
            min_ptm=config.min_ptm,
            min_mean_plddt=config.min_mean_plddt,
        )
        return DataSource(
            kind=config.kind,
            train=pool.train_rowids,
            validation=pool.validation,
            train_count=pool.train_count,
            teacher_dim=None,
            required_positions=pool.max_length + 2,
            residues=set(VALID_RESIDUES),
            root=pool.root,
            pool=pool,
        )

    prepared = load_dataset(config)
    train, validation = prepared.train, prepared.validation
    return DataSource(
        kind=config.kind,
        train=train,
        validation=validation,
        train_count=len(train),
        teacher_dim=prepared.embedding_spec.dimension,
        required_positions=max(len(row.sequence) for row in train + validation) + 2,
        residues={aa for row in train + validation for aa in row.sequence},
        root=prepared.manifest.parent,
        prepared=prepared,
    )
