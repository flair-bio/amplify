"""Residue-preserving tokenization and configurable MLM corruption."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import torch

from modules.post_train.src.config import MLMConfig
from modules.post_train.src.dataset.backbone_pool import BackboneRecord
from modules.post_train.src.dataset.manifest import (
    Record,
    load_embeddings,
)
from modules.post_train.src.model.tokenization import Vocabulary

Batch = dict[str, torch.Tensor]


class StructuralEncoder(Protocol):
    embedding_dim: int

    def encode_batch(
        self, coordinate_batch: list[np.ndarray]
    ) -> list[np.ndarray | torch.Tensor]: ...


def collate_records(
    records: Sequence[Record | BackboneRecord],
    generator: torch.Generator,
    device: torch.device | str,
    *,
    vocabulary: Vocabulary,
    mlm: MLMConfig | None = None,
    structural_encoder: StructuralEncoder | None = None,
    include_structure_targets: bool = True,
    embedding_storage_device: torch.device | str | None = None,
) -> Batch:
    mlm = mlm if mlm is not None else MLMConfig()
    if not records:
        raise ValueError("Cannot collate an empty microbatch.")
    width = max(len(row.sequence) for row in records) + 2
    clean = torch.full((len(records), width), vocabulary.pad_id, dtype=torch.long)
    attention = torch.zeros_like(clean, dtype=torch.bool)
    residues = torch.zeros_like(clean, dtype=torch.bool)
    backbone_records = isinstance(records[0], BackboneRecord)
    if any(isinstance(row, BackboneRecord) != backbone_records for row in records):
        raise ValueError("A microbatch cannot mix backbone and embedding records.")
    vectors = []
    for index, row in enumerate(records):
        length = len(row.sequence)
        clean[index, : length + 2] = torch.tensor(vocabulary.encode(row.sequence))
        attention[index, : length + 2] = True
        residues[index, 1 : length + 1] = True
        if not backbone_records:
            vectors.append(torch.from_numpy(load_embeddings(row)))
    if backbone_records and include_structure_targets:
        if structural_encoder is None:
            raise ValueError("Backbone batches require the frozen MiAE-L encoder.")
        backbone = [row for row in records if isinstance(row, BackboneRecord)]
        targets = structural_encoder.encode_batch([row.coordinates for row in backbone])
        if len(targets) != len(backbone):
            raise ValueError(
                "MiAE-L returned a different number of targets than inputs."
            )
        for row, target in zip(backbone, targets, strict=True):
            if target.shape != (len(row.sequence), structural_encoder.embedding_dim):
                raise ValueError(f"{row.id}: MiAE-L targets are not residue-aligned.")
            vectors.append(
                target if isinstance(target, torch.Tensor) else torch.from_numpy(target)
            )
    elif backbone_records:
        vectors.append(torch.empty((0, 0), dtype=torch.float32))
    masked, labels = clean.clone(), torch.full_like(clean, -100)
    chosen = (
        torch.rand(clean.shape, generator=generator) < mlm.mask_probability
    ) & residues
    labels[chosen] = clean[chosen]
    replace = (
        torch.rand(clean.shape, generator=generator) < mlm.mask_replace_probability
    ) & chosen
    conditional_random = (
        mlm.random_replace_probability / (1 - mlm.mask_replace_probability)
        if mlm.mask_replace_probability < 1
        else 0.0
    )
    random_replace = (
        (torch.rand(clean.shape, generator=generator) < conditional_random)
        & chosen
        & ~replace
    )
    random_ids = torch.randint(vocabulary.size, clean.shape, generator=generator)
    masked[replace] = vocabulary.mask_id
    masked[random_replace] = random_ids[random_replace]
    # Attention comes from the clean sequence: a random PAD is still a residue.
    batch = {
        "clean_input_ids": clean,
        "input_ids": masked,
        "attention_mask": attention,
        "residue_mask": residues,
        "mlm_labels": labels,
    }
    return {
        **{key: value.to(device) for key, value in batch.items()},
        "embeddings": torch.cat(vectors).to(
            device if embedding_storage_device is None else embedding_storage_device
        ),
    }
