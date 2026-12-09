"""Multi-epoch MLM plus latent-alignment lifecycle, diagnostics and native export."""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

from modules.post_train.src.config import PostTrainingConfig
from modules.post_train.src.dataset.collator import collate_records
from modules.post_train.src.dataset.manifest import (
    load_dataset,
    load_embeddings,
)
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
    LocalMetrics,
    RecordTrace,
    gpu_memory_metrics,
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
    requested_device = config.training.device
    device = torch.device(
        "cuda:0" if requested_device in {"auto", "cuda"} else requested_device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "No CUDA GPU is available. Run on a GPU allocation or explicitly "
            "set training.device=cpu for bounded checks."
        )
    run_path = output / "run.json"
    require_clusters = config.training.sampling_policy == "cluster_balanced"
    with load_data_source(config.dataset, require_clusters=require_clusters) as source:
        try:
            return _run(config, source, device, output)
        except BaseException as error:
            try:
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
                if run_path.exists():
                    logger.exception("Could not update failed run status.")
            raise


def _run(
    config: PostTrainingConfig,
    source: DataSource,
    device: torch.device,
    output: Path,
) -> dict[str, Any]:
    options = config.training
    alignment = config.alignment
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("CUDA training requires native BF16 support.")
    logger.info("Using device: %s", device)
    logger.info("Loading dataset: %s", config.dataset.path)
    prepared = load_dataset(config.dataset)
    train, validation = prepared.train, prepared.validation
    # Full checks run once here; batches then read only the feature columns.
    for row in tqdm(
        train + validation,
        desc="Checking embedding files",
        unit="protein",
        dynamic_ncols=True,
    ):
        load_embeddings(row)
    logger.info(
        "Dataset ready: %d training proteins, %d validation proteins, %d embedding features",
        len(train),
        len(validation),
        prepared.embedding_spec.dimension,
    )
    steps_per_epoch, dropped = divmod(len(train), options.batch_size)
    if not steps_per_epoch:
        raise ValueError("training.batch_size exceeds the number of training proteins.")
    if dropped:
        logger.warning(
            "Dropping %d of %d training proteins per epoch (reshuffled each epoch) "
            "to keep full batches.",
            dropped,
            len(train),
        )
    if train_count < options.batch_size:
        raise ValueError("The training split must contain at least one full batch.")
    if options.sampling_policy == "cluster_balanced":
        if source.training_clusters is None:
            raise ValueError(
                "cluster_balanced sampling requires validated training cluster metadata."
            )
        if source.training_clusters.cluster_count < options.batch_size:
            raise ValueError(
                "A training batch cannot exceed the number of eligible training clusters."
            )
    if config.training.max_steps is None:
        steps = train_count // options.batch_size
        if steps < 1:
            raise ValueError("The training split is smaller than one optimizer batch.")
        omitted_records = train_count - steps * options.batch_size
    else:
        steps = config.training.max_steps
        omitted_records = 0
    checkpoint = config.student.checkpoint.expanduser().resolve(strict=True)
    input_roots = [checkpoint, dataset_root]
    teacher_checkpoint = (
        config.teacher.checkpoint.expanduser().resolve(strict=True)
        if source.kind == "backbone_pool"
        else None
    )
    if teacher_checkpoint is not None:
        input_roots.append(teacher_checkpoint)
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
    vocabulary = load_vocabulary(
        checkpoint,
        residues=residues,
    )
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
    # Reset model-initialization RNG consumption before seeded training batches.
    seed_everything(config.seed)
    sampling_seed = config.effective_sampling_seed
    output.mkdir(parents=True, exist_ok=False)
    resolved = config.model_dump(mode="json")
    resolved["sampling_seed"] = sampling_seed
    resolved["training"]["device"] = str(device)
    resolved["output_dir"] = str(output)
    resolved["student"]["checkpoint"] = str(checkpoint)
    if source.hub_revision is None:
        resolved["dataset"]["path"] = str(
            Path(config.dataset.path).expanduser().absolute()
        )
    if teacher_checkpoint is not None:
        resolved["teacher"]["checkpoint"] = str(teacher_checkpoint)
    provenance = {
        "manifest": str(source.manifest_path),
        "hub_revision": source.hub_revision,
        "dataset_metadata": source.metadata,
        "student_checkpoint": str(checkpoint),
        "sampling_policy": options.sampling_policy,
        "seeds": {
            "training": config.seed,
            "sampling": sampling_seed,
        },
    }
    if teacher_checkpoint is not None:
        provenance["structural_teacher"] = {"checkpoint": str(teacher_checkpoint)}
    run_record: dict[str, Any] = {
        "status": "running",
        "config": resolved,
        "provenance": provenance,
        "checkpoints": [],
    }
    run_path = output / "run.json"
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
        options.sampling_policy,
        config.seed,
        sampling_seed,
        f", max_steps={options.max_steps}" if options.max_steps is not None else "",
        output,
    )

    def validate_model() -> dict[str, Any]:
        return validate(
            model,
            validation,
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
    processed_residues = 0
    seen_record_ids: set[str] = set()
    seen_cluster_ids: set[str] = set()
    has_cluster_trace = False
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    with (
        LocalMetrics(output / "metrics.jsonl") as local_metrics,
        RecordTrace(output / "sampled_records.jsonl") as record_trace,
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
        for step in range(steps):
            begin = time.perf_counter()
            epoch, epoch_step = divmod(step, steps_per_epoch)
            if not epoch_step:
                order = torch.randperm(len(train), generator=shuffler).tolist()
            indices = order[
                epoch_step * options.batch_size : (epoch_step + 1) * options.batch_size
            ]
            batches = [
                collate_records(
                    rows[micro : micro + options.microbatch_size],
                    torch.Generator().manual_seed(
                        config.seed + step * 1000003 + micro // options.microbatch_size
                    ),
                    device,
                    vocabulary=vocabulary,
                    mlm=config.mlm,
                    structural_encoder=structural_encoder,
                    embedding_storage_device=(
                        "cpu" if structural_encoder is not None else device
                    ),
                )
                for micro in range(0, options.batch_size, options.microbatch_size)
            ]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            teacher_collation_seconds = time.perf_counter() - data_target_begin
            del rows
            optimizer.zero_grad(set_to_none=True)
            student_backward_begin = time.perf_counter()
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
            processed_residues += int(metrics["aligned_residues"])
            if step == 0 and config.wandb.enabled:
                metrics["gradient_norms_before_clipping"] = gradient_norms(model)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), options.gradient_clip, error_if_nonfinite=True
            )
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inverse_temperature = max(
                math.exp(float(model.logit_scale)), alignment.min_inverse_temperature
            )
            epoch_end = epoch_step + 1 == steps_per_epoch
            last_step = step + 1 == steps
            row = {
                "step": step + 1,
                "epoch": epoch + 1,
                **metrics,
                "gradient_norm": float(norm),
                "step_seconds": step_seconds,
                "teacher_collation_seconds": teacher_collation_seconds,
                "student_backward_seconds": student_backward_seconds,
                "encoder_lr": options.encoder_lr,
                "head_lr": options.head_lr,
                "temperature": 1 / inverse_temperature,
            }
            if model.logit_bias is not None:
                row["logit_bias"] = float(model.logit_bias)
            if (step + 1) % options.validation_interval == 0 or epoch_end or last_step:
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
            if epoch_end and not last_step:
                progress.set_description_str(f"Exporting (epoch {epoch + 1})")
                saved = export_student(model, checkpoint, output / f"epoch_{epoch + 1}")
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
                "proteins": len(train),
                "dropped_proteins_per_epoch": dropped,
                "residues": sum(len(row.sequence) for row in train),
                "metrics": final_training_metrics,
            },
            "validation": final_validation_metrics,
        }
        run_record["runtime"] = {
            "elapsed_seconds": time.perf_counter() - started,
            "gpu_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else None
            ),
            **gpu_memory_metrics(device),
        }
        run_record["status"] = "completed"
        run_path.write_text(json.dumps(run_record, indent=2, allow_nan=False) + "\n")
        progress.set_description_str("Completed")
    logger.info("Exported checkpoint: %s", export)
    return run_record
