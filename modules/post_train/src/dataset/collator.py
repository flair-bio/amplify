"""Residue-preserving tokenization and configurable MLM corruption."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from modules.post_train.src.config import MLMConfig
from modules.post_train.src.dataset.backbone_pool import BackboneRecord
from modules.post_train.src.dataset.manifest import (
    Record,
    read_embeddings,
)
from modules.post_train.src.model.tokenization import Vocabulary

Batch = dict[str, torch.Tensor]


class StructuralEncoder(Protocol):
    embedding_dim: int

    def encode_batch(
        self, coordinate_batch: list[NDArray[np.float32]]
    ) -> Sequence[NDArray[np.float32] | torch.Tensor]: ...


def collate_records(
    records: Sequence[Record | BackboneRecord],
    generator: torch.Generator,
    device: torch.device | str,
    *,
    vocabulary: Vocabulary,
    mlm: MLMConfig | None = None,
    structural_encoder: StructuralEncoder | None = None,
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
        if isinstance(row, Record):
            vectors.append(torch.from_numpy(read_embeddings(row)))
    if backbone_records:
        if structural_encoder is None:
            raise ValueError("Backbone records require a structural encoder.")
        backbone_rows = [row for row in records if isinstance(row, BackboneRecord)]
        targets = structural_encoder.encode_batch(
            [row.coordinates for row in backbone_rows]
        )
        if len(targets) != len(backbone_rows):
            raise ValueError("Structural encoder returned the wrong number of targets.")
        for row, target in zip(backbone_rows, targets, strict=True):
            value = torch.as_tensor(target)
            if value.shape != (len(row.sequence), structural_encoder.embedding_dim):
                raise ValueError(
                    f"{row.id}: structural targets must be residue-aligned."
                )
            vectors.append(value)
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
        "embeddings": torch.cat(vectors).to(device),
    }
