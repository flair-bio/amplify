"""Common interface for precomputed targets and streaming backbones."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from modules.post_train.src.config import DatasetConfig
from modules.post_train.src.dataset.backbone_pool import (
    VALID_RESIDUES,
    BackbonePool,
    BackboneRecord,
)
from modules.post_train.src.dataset.manifest import (
    PreparedDataset,
    Record,
    load_dataset,
    load_embeddings,
)


@dataclass
class DataSource:
    validation: list[Record] | list[BackboneRecord]
    train_count: int
    train_residues: int
    required_positions: int
    residues: set[str]
    root: Path | None
    hub_revision: str | None
    metadata: dict[str, Any]
    prepared: PreparedDataset | None = None
    pool: BackbonePool | None = None

    def training_records(
        self, seed: int, buffer_size: int, generator: torch.Generator
    ) -> Generator[Record | BackboneRecord, None, None]:
        if self.pool is not None:
            yield from self.pool.training_records(seed, buffer_size)
        else:
            assert self.prepared is not None
            for index in torch.randperm(len(self.prepared.train), generator=generator):
                yield self.prepared.train[int(index)]


def load_data_source(config: DatasetConfig) -> DataSource:
    if config.kind == "backbone_pool":
        pool = BackbonePool(config)
        return DataSource(
            validation=pool.validation,
            train_count=pool.train_count,
            train_residues=pool.train_residues,
            required_positions=pool.max_length + 2,
            residues=set(VALID_RESIDUES),
            root=pool.root,
            hub_revision=pool.hub_revision,
            metadata={
                "kind": "backbone_pool",
                "training_records": pool.total_train_count,
                "eligible_training_records": pool.train_count,
                "validation_records": len(pool.validation),
            },
            pool=pool,
        )

    prepared = load_dataset(config)
    records = prepared.train + prepared.validation
    for row in records:
        load_embeddings(row)
    return DataSource(
        validation=prepared.validation,
        train_count=len(prepared.train),
        train_residues=sum(len(row.sequence) for row in prepared.train),
        required_positions=max(len(row.sequence) for row in records) + 2,
        residues={aa for row in records for aa in row.sequence},
        root=prepared.manifest.parent,
        hub_revision=prepared.hub_revision,
        metadata=prepared.metadata,
        prepared=prepared,
    )
