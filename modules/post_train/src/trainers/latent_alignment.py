"""Latent-alignment optimization, gradient-cache replay and validation diagnostics."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import islice
from typing import Any

import torch
from tqdm.auto import tqdm

from modules.post_train.src.config import MLMConfig, TrainingConfig
from modules.post_train.src.dataset.collator import Batch, collate_records
from modules.post_train.src.dataset.manifest import Record
from modules.post_train.src.dataset.sharded import ShardedDataset, ShardedRecord
from modules.post_train.src.model.alignment import AlignmentModel, forward
from modules.post_train.src.model.tokenization import Vocabulary
from modules.post_train.src.trainers.losses import (
    contrastive_chunk,
    mlm_sum,
    sigmoid_chunk,
)
from modules.post_train.src.utils.seed import capture_rng, restore_rng


def latent_chunk(
    model: AlignmentModel,
    sequence: torch.Tensor,
    structure: torch.Tensor,
    start: int,
    stop: int,
) -> torch.Tensor:
    """Configured pool loss for anchors start:stop; chunks sum to the pool mean."""
    options = model.alignment
    if options.loss == "siglip":
        assert model.logit_bias is not None
        return sigmoid_chunk(
            sequence,
            structure,
            model.logit_scale,
            model.logit_bias,
            start,
            stop,
            min_inverse_temperature=options.min_inverse_temperature,
        )
    return contrastive_chunk(
        sequence,
        structure,
        model.logit_scale,
        start,
        stop,
        min_inverse_temperature=options.min_inverse_temperature,
    )


def cached_backward(
    model: AlignmentModel,
    batches: list[Batch],
    pool_microbatches: int,
    *,
    mlm_weight: float,
    anchor_chunk_size: int = 1024,
    verify_replay: bool = False,
) -> dict[str, float | int]:
    """Accumulate one update's gradients; caller zeroes, clips and steps.

    RNG order matches a dense pass running every clean (alignment) forward, then
    every masked (MLM) forward. The masked forward is skipped when mlm_weight is 0.
    """
    if pool_microbatches < 1 or anchor_chunk_size < 1 or not batches:
        raise ValueError("Require batches and positive contrastive chunk sizes.")
    device = batches[0]["input_ids"].device
    use_mlm = mlm_weight > 0
    states, sequence_parts, structure_parts, sizes = [], [], [], []
    masked_count = sum(int((batch["mlm_labels"] != -100).sum()) for batch in batches)
    with torch.no_grad():
        for batch in batches:
            states.append(capture_rng(device))
            output = forward(model, batch, mlm=False)
            sequence_parts.append(output["sequence"].detach())
            structure_parts.append(output["structure"].detach())
            sizes.append(len(output["sequence"]))
            del output
    after_cache = capture_rng(device)
    sequence, structure = torch.cat(sequence_parts), torch.cat(structure_parts)
    if sequence.dtype in (torch.float16, torch.bfloat16):
        sequence, structure = sequence.float(), structure.float()
    sequence = sequence.detach().requires_grad_(True)
    structure = structure.detach().requires_grad_(True)
    del sequence_parts, structure_parts
    total_residues = sum(sizes)
    latent_value, mlm_value, offset = 0.0, 0.0, 0
    for begin in range(0, len(batches), pool_microbatches):
        pool_end = min(begin + pool_microbatches, len(batches))
        pool_size = sum(sizes[begin:pool_end])
        if pool_size < 2:
            raise ValueError("A contrastive pool needs at least two residues.")
        for start in range(0, pool_size, anchor_chunk_size):
            loss = latent_chunk(
                model,
                sequence[offset : offset + pool_size],
                structure[offset : offset + pool_size],
                start,
                min(start + anchor_chunk_size, pool_size),
            ) * (pool_size / total_residues)
            (model.alignment.loss_weight * loss).backward()
            latent_value += float(loss.detach())
        offset += pool_size
    sequence_gradient, structure_gradient = sequence.grad, structure.grad
    assert sequence_gradient is not None and structure_gradient is not None
    offset = 0
    mlm_state = after_cache
    try:
        for state, batch, size in zip(states, batches, sizes, strict=True):
            restore_rng(state, device)
            output = forward(model, batch, mlm=False)
            if verify_replay:
                for key, expected in (("sequence", sequence), ("structure", structure)):
                    torch.testing.assert_close(
                        output[key].to(expected.dtype),
                        expected[offset : offset + size],
                        rtol=1e-5,
                        atol=1e-6,
                    )
            surrogate = (
                output["sequence"].to(sequence_gradient.dtype)
                * sequence_gradient[offset : offset + size]
            ).sum()
            surrogate += (
                output["structure"].to(structure_gradient.dtype)
                * structure_gradient[offset : offset + size]
            ).sum()
            if use_mlm:
                restore_rng(mlm_state, device)
                logits = forward(model, batch, align=False)["mlm_logits"]
                mlm_state = capture_rng(device)
                mlm = mlm_sum(logits, batch["mlm_labels"]) / max(1, masked_count)
                surrogate = surrogate + mlm_weight * mlm
                mlm_value += float(mlm.detach())
                del logits, mlm
            surrogate.backward()
            offset += size
            del output, surrogate
    finally:
        restore_rng(mlm_state, device)
    metrics: dict[str, float | int] = {
        "latent": latent_value,
        "total": (mlm_weight * mlm_value + model.alignment.loss_weight * latent_value),
        "masked_residues": masked_count,
        "aligned_residues": total_residues,
    }
    # Training MLM is unmeasured when skipped; validation still reports it.
    return {"mlm": mlm_value, **metrics} if use_mlm else metrics


def make_optimizer(model: AlignmentModel, options: TrainingConfig) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        [
            {
                "params": [
                    parameter
                    for parameter in model.student.parameters()
                    if parameter.requires_grad
                ],
                "lr": options.encoder_lr,
            },
            {
                "params": [
                    parameter
                    for name, parameter in model.named_parameters()
                    if not name.startswith("student.")
                ],
                "lr": options.head_lr,
            },
        ],
        betas=options.betas,
        weight_decay=options.weight_decay,
    )


def gradient_norms(model: AlignmentModel) -> dict[str, float]:
    groups: dict[str, list[torch.Tensor]] = {
        "encoder": [],
        "mlm_decoder": [],
        "projections": [],
        "temperature": [],
    }
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            role = (
                "encoder"
                if name.startswith("student.amplify.")
                else (
                    "mlm_decoder"
                    if name.startswith("student.lm_head.")
                    else "temperature"
                    if name in ("logit_scale", "logit_bias")
                    else "projections"
                )
            )
            groups[role].append(parameter.grad.detach().float().square().sum())
    return {
        role: float(torch.stack(values).sum().sqrt()) if values else 0.0
        for role, values in groups.items()
    }


@torch.no_grad()
def validate(
    model: AlignmentModel,
    records: Sequence[Record | ShardedRecord] | ShardedDataset,
    seed: int,
    device: torch.device,
    *,
    vocabulary: Vocabulary,
    mlm: MLMConfig | None = None,
    pool_proteins: int = 256,
    microbatch_size: int = 32,
    anchor_chunk_size: int = 1024,
) -> dict[str, Any]:
    """Fixed-mask MLM, latent loss and seq->struct top-1 over deterministic pools."""
    if min(pool_proteins, microbatch_size, anchor_chunk_size) < 1:
        raise ValueError(
            "Validation pool, microbatch and chunk sizes must be positive."
        )
    was_training = model.training
    rng = capture_rng(device)
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    stream: Iterator[Record | ShardedRecord]
    if isinstance(records, ShardedDataset):
        total_proteins = records.val_count
        stream = records.iter_split("validation", batch_size=microbatch_size)
    else:
        ordered = sorted(records, key=lambda row: (row.source, row.id))
        total_proteins = len(ordered)
        stream = iter(ordered)
    per_source: dict[str, list[float]] = {}
    latent_sum, correct, aligned = 0.0, 0, 0
    try:
        with tqdm(
            total=total_proteins,
            desc="Validation",
            unit="protein",
            leave=False,
            dynamic_ncols=True,
        ) as progress:
            processed = 0
            while processed < total_proteins:
                pool_target = min(pool_proteins, total_proteins - processed)
                sequence_parts, structure_parts = [], []
                in_pool = 0
                while in_pool < pool_target:
                    rows = list(
                        islice(stream, min(microbatch_size, pool_target - in_pool))
                    )
                    if not rows:
                        raise ValueError("Validation stream ended unexpectedly.")
                    batch = collate_records(
                        rows, generator, device, vocabulary=vocabulary, mlm=mlm
                    )
                    output = forward(model, batch)
                    for index, row in enumerate(rows):
                        labels = batch["mlm_labels"][index]
                        entry = per_source.setdefault(row.source, [0.0, 0.0])
                        entry[0] += float(mlm_sum(output["mlm_logits"][index], labels))
                        entry[1] += int((labels != -100).sum())
                    sequence_parts.append(output["sequence"].float())
                    structure_parts.append(output["structure"].float())
                    in_pool += len(rows)
                    processed += len(rows)
                    progress.update(len(rows))
                sequence, structure = (
                    torch.cat(sequence_parts),
                    torch.cat(structure_parts),
                )
                for start in range(0, len(sequence), anchor_chunk_size):
                    stop = min(start + anchor_chunk_size, len(sequence))
                    # Chunk losses sum to the pool mean; weight pools by residues.
                    latent_sum += float(
                        latent_chunk(model, sequence, structure, start, stop)
                    ) * len(sequence)
                    predicted = (sequence[start:stop] @ structure.T).argmax(dim=-1)
                    target = torch.arange(start, stop, device=predicted.device)
                    correct += int((predicted == target).sum())
                aligned += len(sequence)
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            close()
        model.train(was_training)
        restore_rng(rng, device)
    if not per_source or any(count == 0 for _, count in per_source.values()):
        raise ValueError("Fixed validation masks selected no residues for a source.")
    count = int(sum(entry[1] for entry in per_source.values()))
    source_means = {
        source: nll / number for source, (nll, number) in per_source.items()
    }
    return {
        "mlm": sum(entry[0] for entry in per_source.values()) / count,
        "latent": latent_sum / aligned,
        "retrieval_accuracy": correct / aligned,
        "masked_residues": count,
        "aligned_residues": aligned,
        "proteins": total_proteins,
        "sources": source_means,
        "balanced_mlm": sum(source_means.values()) / len(source_means),
    }
