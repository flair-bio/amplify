"""Multi-epoch MLM plus latent-alignment lifecycle, diagnostics and native export."""

from __future__ import annotations

import json
import logging
import math
import time
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

from modules.post_train.src.config import PostTrainingConfig
from modules.post_train.src.dataset.collator import collate_records
from modules.post_train.src.dataset.manifest import (
    PreparedDataset,
    load_embeddings,
)
from modules.post_train.src.dataset.sharded import ShardedDataset, load_data_source
from modules.post_train.src.model.alignment import (
    AlignmentModel,
    export_student,
    load_student,
)
from modules.post_train.src.model.lora import add_lora
from modules.post_train.src.model.tokenization import load_vocabulary
from modules.post_train.src.trainers.latent_alignment import (
    cached_backward,
    gradient_norms,
    make_optimizer,
    validate,
)
from modules.post_train.src.utils.seed import seed_everything
from modules.post_train.src.utils.tracking import (
    log_wandb,
    wandb_metrics,
    wandb_run,
)

logger = logging.getLogger(__name__)


def resolve_device(requested: str) -> torch.device:
    if requested in ("auto", "cuda"):
        if not torch.cuda.is_available():
            raise ValueError(
                "No CUDA GPU is available. Run on a GPU allocation or explicitly "
                "set training.device=cpu for bounded checks."
            )
        return torch.device("cuda:0")
    return torch.device(requested)


def run(config: PostTrainingConfig) -> dict[str, Any]:
    output = config.output_dir.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    device = resolve_device(config.training.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                "No CUDA GPU is available. Run on a GPU allocation or explicitly "
                "set training.device=cpu for bounded checks."
            )
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("CUDA training requires native BF16 support.")
    logger.info("Using device: %s", device)
    logger.info("Loading dataset: %s", config.dataset.path)
    source = load_data_source(config.dataset)
    run_path = output / "run.json"
    try:
        return _run(config, source, device, output, run_path)
    except BaseException as error:
        try:
            if run_path.is_file():
                run_record = json.loads(run_path.read_text())
                if run_record.get("status") == "running":
                    run_record["status"] = "failed"
                    run_record["failure"] = {
                        "type": type(error).__name__,
                        "message": str(error)[:1000],
                    }
                    run_path.write_text(
                        json.dumps(run_record, indent=2, allow_nan=False) + "\n"
                    )
        except Exception:
            logger.exception("Could not update failed run status.")
        raise


def _run(
    config: PostTrainingConfig,
    source: PreparedDataset | ShardedDataset,
    device: torch.device,
    output: Path,
    run_path: Path,
) -> dict[str, Any]:
    options = config.training
    alignment = config.alignment
    sharded = isinstance(source, ShardedDataset)
    if isinstance(source, ShardedDataset):
        train_count = source.train_count
        val_count = source.val_count
        train_residues = source.train_residues
        teacher_dim = source.embedding_dim
        required_positions = source.max_length + 2
        residues = source.residues
        dataset_root = source.root
        hub_revision = source.hub_revision
        dataset_metadata = source.metadata
        manifest_path: Path | None = None
    else:
        train, validation = source.train, source.validation
        # Full checks run once here; batches then read only the feature columns.
        for row in tqdm(
            train + validation,
            desc="Checking embedding files",
            unit="protein",
            dynamic_ncols=True,
        ):
            load_embeddings(row)
        train_count = len(train)
        val_count = len(validation)
        train_residues = sum(len(row.sequence) for row in train)
        teacher_dim = source.embedding_spec.dimension
        required_positions = max(len(row.sequence) for row in train + validation) + 2
        residues = {aa for row in train + validation for aa in row.sequence}
        dataset_root = source.manifest.parent
        hub_revision = source.hub_revision
        dataset_metadata = source.metadata
        manifest_path = source.manifest
    logger.info(
        "Dataset ready: %d training proteins, %d validation proteins, %d embedding features",
        train_count,
        val_count,
        teacher_dim,
    )
    steps_per_epoch = math.ceil(train_count / options.batch_size)
    dropped = 0
    checkpoint = config.student.checkpoint.expanduser().resolve(strict=True)
    input_roots = [checkpoint]
    if dataset_root is not None:
        input_roots.append(dataset_root)
    for input_root in input_roots:
        if (
            output == input_root
            or output in input_root.parents
            or input_root in output.parents
        ):
            raise ValueError(
                "Output and input data/checkpoint directories must not be nested."
            )
    seed_everything(config.seed)
    logger.info("Loading student checkpoint: %s", checkpoint)
    vocabulary = load_vocabulary(checkpoint, residues=residues)
    student = load_student(
        checkpoint,
        device,
        trust_remote_code=config.student.trust_remote_code,
        required_positions=required_positions,
        vocabulary=vocabulary,
    )
    if config.lora.enabled:
        adapted = add_lora(student, config.lora)
        logger.info(
            "LoRA (rank %d) on %d linear layers; %d trainable student parameters",
            config.lora.rank,
            adapted,
            sum(p.numel() for p in student.parameters() if p.requires_grad),
        )
    model = AlignmentModel(
        student,
        alignment,
        teacher_dim=teacher_dim,
    ).to(device)
    optimizer = make_optimizer(model, options)
    seed_everything(config.seed)
    output.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    resolved["training"]["device"] = str(device)
    resolved["output_dir"] = str(output)
    resolved["student"]["checkpoint"] = str(checkpoint)
    if hub_revision is None:
        resolved["dataset"]["path"] = str(
            Path(config.dataset.path).expanduser().absolute()
        )
    provenance: dict[str, Any] = {
        "hub_revision": hub_revision,
        "dataset_metadata": dataset_metadata,
        "student_checkpoint": str(checkpoint),
    }
    if manifest_path is not None:
        provenance["manifest"] = str(manifest_path)
    run_record: dict[str, Any] = {
        "status": "running",
        "config": resolved,
        "provenance": provenance,
        "checkpoints": [],
    }
    run_path.write_text(json.dumps(run_record, indent=2, allow_nan=False) + "\n")
    shuffler = torch.Generator().manual_seed(config.seed)
    # max_steps overrides epochs; its last epoch may be partial.
    steps = options.max_steps or options.epochs * steps_per_epoch
    epochs = math.ceil(steps / steps_per_epoch)
    logger.info(
        "Starting %d updates over %d epochs (batch %d, pool %d, microbatch %d); "
        "output: %s",
        steps,
        epochs,
        options.batch_size,
        alignment.pool_proteins,
        options.microbatch_size,
        output,
    )

    def validate_model() -> dict[str, Any]:
        val_records = source if isinstance(source, ShardedDataset) else source.validation
        return validate(
            model,
            val_records,
            config.seed,
            device,
            vocabulary=vocabulary,
            mlm=config.mlm,
            pool_proteins=alignment.pool_proteins,
            microbatch_size=options.microbatch_size,
            anchor_chunk_size=options.anchor_chunk_size,
        )

    final_training_metrics: dict[str, Any] = {}
    final_validation_metrics: dict[str, Any] = {}
    started = time.perf_counter()
    model.train()
    with (
        ExitStack() as streams,
        wandb_run(config, output, resolved, device),
        tqdm(
            total=steps,
            desc="Starting",
            unit="update",
            dynamic_ncols=True,
        ) as progress,
    ):
        progress.set_description_str("Validating (initial)")
        initial_validation = validate_model()
        initial_row: dict[str, Any] = {"step": 0, "validation": initial_validation}
        log_wandb(wandb_metrics(initial_row), step=initial_row["step"], device=device)
        latest_validation = {
            f"val_{key}": f"{initial_validation[key]:.4f}" for key in ("mlm", "latent")
        }
        progress.set_description_str("Post-training")
        progress.set_postfix(latest_validation, refresh=False)
        stream = None
        order: list[int] = []
        for step in range(steps):
            begin = time.perf_counter()
            epoch, epoch_step = divmod(step, steps_per_epoch)
            if not epoch_step:
                if isinstance(source, ShardedDataset):
                    if stream is not None:
                        stream.close()
                    # Epoch 0 replays the frozen order_index order; later epochs reshuffle.
                    stream = source.iter_split(
                        "train",
                        batch_size=options.microbatch_size,
                        shuffle_seed=None
                        if epoch == 0
                        else (config.seed + epoch) % 2**32,
                    )
                    streams.callback(stream.close)
                else:
                    order = torch.randperm(train_count, generator=shuffler).tolist()
            expected_batch = min(
                options.batch_size, train_count - epoch_step * options.batch_size
            )
            if sharded:
                assert stream is not None
                rows = list(islice(stream, expected_batch))
                if len(rows) != expected_batch:
                    raise ValueError(
                        "Training stream ended before the expected epoch size."
                    )
            else:
                assert isinstance(source, PreparedDataset)
                indices = order[
                    epoch_step * options.batch_size : epoch_step * options.batch_size
                    + expected_batch
                ]
                rows = [source.train[index] for index in indices]
            batches = [
                collate_records(
                    rows[micro : micro + options.microbatch_size],
                    torch.Generator().manual_seed(
                        config.seed + step * 1000003 + micro // options.microbatch_size
                    ),
                    device,
                    vocabulary=vocabulary,
                    mlm=config.mlm,
                )
                for micro in range(0, len(rows), options.microbatch_size)
            ]
            del rows
            optimizer.zero_grad(set_to_none=True)
            metrics: dict[str, Any] = dict(
                cached_backward(
                    model,
                    batches,
                    alignment.pool_proteins // options.microbatch_size,
                    mlm_weight=config.mlm.loss_weight,
                    anchor_chunk_size=options.anchor_chunk_size,
                    verify_replay=step == 0,
                )
            )
            if step == 0 and config.wandb.enabled:
                metrics["gradient_norms_before_clipping"] = gradient_norms(model)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), options.gradient_clip, error_if_nonfinite=True
            )
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inverse_temperature = max(
                math.exp(float(model.logit_scale.detach())),
                alignment.min_inverse_temperature,
            )
            epoch_end = epoch_step + 1 == steps_per_epoch
            last_step = step + 1 == steps
            scheduled_checkpoint = (
                step + 1 in options.checkpoint_steps and not last_step
            )
            row = {
                "step": step + 1,
                "epoch": epoch + 1,
                **metrics,
                "gradient_norm": float(norm),
                "step_seconds": time.perf_counter() - begin,
                "encoder_lr": options.encoder_lr,
                "head_lr": options.head_lr,
                "temperature": 1 / inverse_temperature,
            }
            if model.logit_bias is not None:
                row["logit_bias"] = float(model.logit_bias.detach())
            if (
                (step + 1) % options.validation_interval == 0
                or epoch_end
                or last_step
                or scheduled_checkpoint
            ):
                progress.set_description_str(f"Validating (step {step + 1})")
                row["validation"] = validate_model()
            final_training_metrics = {
                key: row[key] for key in ("mlm", "latent", "total") if key in row
            }
            if "validation" in row:
                final_validation_metrics = row["validation"]
                latest_validation = {
                    f"val_{key}": f"{row['validation'][key]:.4f}"
                    for key in ("mlm", "latent")
                }
            log_wandb(wandb_metrics(row), step=row["step"], device=device)
            postfix = {
                key: f"{row[key]:.4f}"
                for key in ("total", "mlm", "latent")
                if key in row
            }
            postfix.update(latest_validation)
            progress.set_description_str("Post-training")
            progress.set_postfix(postfix, refresh=False)
            progress.update(row["step"] - progress.n)
            del batches
            if scheduled_checkpoint or (epoch_end and not last_step):
                label = f"step {step + 1}" if scheduled_checkpoint else f"epoch {epoch + 1}"
                export_dir = (
                    output / f"step_{step + 1}"
                    if scheduled_checkpoint
                    else output / f"epoch_{epoch + 1}"
                )
                progress.set_description_str(f"Exporting ({label})")
                saved = export_student(model, checkpoint, export_dir)
                model.train()
                run_record["checkpoints"].append(
                    {
                        "epoch": epoch + 1,
                        "step": step + 1,
                        "path": str(saved),
                        "validation": row["validation"],
                    }
                )
                run_path.write_text(
                    json.dumps(run_record, indent=2, allow_nan=False) + "\n"
                )
        progress.set_description_str("Exporting")
        export = export_student(model, checkpoint, output)
        run_record["checkpoint"] = {
            "path": str(export),
            "selection": (
                f"final_after_{epochs}_epochs"
                if options.max_steps is None
                else f"final_after_{steps}_steps"
            ),
        }
        run_record["checkpoints"].append(
            {
                "epoch": epochs,
                "step": steps,
                "path": str(export),
                "validation": final_validation_metrics,
            }
        )
        run_record["results"] = {
            "training": {
                "steps": steps,
                "epochs": epochs,
                "proteins": train_count,
                "dropped_proteins_per_epoch": dropped,
                "residues": train_residues,
                "metrics": final_training_metrics,
            },
            "validation": final_validation_metrics,
        }
        run_record["runtime"] = {
            "elapsed_seconds": time.perf_counter() - started,
            "gpu_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else None
            ),
        }
        run_record["status"] = "completed"
        run_path.write_text(json.dumps(run_record, indent=2, allow_nan=False) + "\n")
        progress.set_description_str("Completed")
    logger.info("Exported checkpoint: %s", export)
    return run_record
