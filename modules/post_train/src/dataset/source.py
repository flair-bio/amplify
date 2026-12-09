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
    prepared: PreparedDataset | None = None
    pool: BackbonePool | None = None

    @property
    def validation(self) -> list[Record] | list[BackboneRecord]:
        if self.pool is not None:
            return self.pool.validation
        assert self.prepared is not None
        return self.prepared.validation

    @property
    def train_count(self) -> int:
        if self.pool is not None:
            return self.pool.train_count
        assert self.prepared is not None
        return len(self.prepared.train)

    @property
    def train_residues(self) -> int:
        if self.pool is not None:
            return self.pool.train_residues
        assert self.prepared is not None
        return sum(len(row.sequence) for row in self.prepared.train)

    @property
    def required_positions(self) -> int:
        if self.pool is not None:
            return self.pool.max_length + 2
        assert self.prepared is not None
        return (
            max(
                len(row.sequence)
                for row in self.prepared.train + self.prepared.validation
            )
            + 2
        )

    @property
    def residues(self) -> set[str]:
        if self.pool is not None:
            return set(VALID_RESIDUES)
        assert self.prepared is not None
        return {
            aa
            for row in self.prepared.train + self.prepared.validation
            for aa in row.sequence
        }

    @property
    def root(self) -> Path | None:
        if self.pool is not None:
            return self.pool.root
        assert self.prepared is not None
        return self.prepared.manifest.parent

    @property
    def hub_revision(self) -> str | None:
        if self.pool is not None:
            return self.pool.hub_revision
        assert self.prepared is not None
        return self.prepared.hub_revision

    @property
    def metadata(self) -> dict[str, Any]:
        if self.pool is not None:
            return {
                "kind": "backbone_pool",
                "training_records": self.pool.total_train_count,
                "eligible_training_records": self.train_count,
                "validation_records": len(self.validation),
            }
        assert self.prepared is not None
        return self.prepared.metadata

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
        return DataSource(pool=BackbonePool(config))
    prepared = load_dataset(config)
    for row in prepared.train + prepared.validation:
        load_embeddings(row)
    return DataSource(prepared=prepared)
