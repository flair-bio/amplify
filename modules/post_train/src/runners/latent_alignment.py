"""One-pass MLM plus latent-alignment lifecycle, diagnostics and native export."""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import torch
from tqdm.auto import tqdm

from modules.post_train.src.config import PostTrainingConfig
from modules.post_train.src.dataset.collator import collate_records
from modules.post_train.src.dataset.source import DataSource, load_data_source
from modules.post_train.src.model.alignment import (
    AlignmentModel,
    export_student,
    load_student,
)
from modules.post_train.src.model.miae import MiAEEncoder
from modules.post_train.src.model.tokenization import load_vocabulary
from modules.post_train.src.trainers.latent_alignment import (
    cached_backward,
    gradient_norms,
    make_optimizer,
    sample_cluster_balanced_indices,
    sample_training_indices,
    seed_everything,
    validation_mlm,
)
from modules.post_train.src.utils.tracking import (
    LocalMetrics,
    RecordTrace,
    gpu_memory_metrics,
    log_wandb,
    wandb_metrics,
    wandb_run,
)

logger = logging.getLogger(__name__)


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
    train_count = source.train_count
    validation = source.validation
    teacher_dim = source.teacher_dim
    required_positions = source.required_positions
    residues = source.residues
    dataset_root = source.root
    if source.kind == "backbone_pool":
        filter_parts = []
        if config.dataset.min_ptm is not None:
            filter_parts.append(f"min_ptm={config.dataset.min_ptm}")
        if config.dataset.min_mean_plddt is not None:
            filter_parts.append(f"min_mean_plddt={config.dataset.min_mean_plddt}")
        cluster_note = (
            f", {source.training_clusters.cluster_count} eligible clusters"
            if source.training_clusters is not None
            else ""
        )
        filter_note = f" ({', '.join(filter_parts)})" if filter_parts else ""
        logger.info(
            "Backbone pool ready: %d eligible training proteins%s, %d fixed validation proteins%s",
            train_count,
            cluster_note,
            len(validation),
            filter_note,
        )
    else:
        logger.info(
            "Dataset ready: %d training proteins, %d validation proteins, %d embedding features",
            train_count,
            len(validation),
            teacher_dim,
        )
    if source.kind == "precomputed_embeddings" and (
        config.training.max_steps is None and train_count % options.batch_size
    ):
        raise ValueError(
            "Training count must divide batch_size exactly: no dropping or repetition."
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
    structural_encoder = None
    if teacher_checkpoint is not None:
        logger.info("Loading frozen MiAE-L checkpoint: %s", teacher_checkpoint)
        structural_encoder = MiAEEncoder(
            teacher_checkpoint,
            device,
        )
        teacher_dim = structural_encoder.embedding_dim
    if teacher_dim is None:
        raise ValueError("The training data source has no teacher embedding dimension.")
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
        "metrics_file": "metrics.jsonl",
        "record_trace_file": "sampled_records.jsonl",
    }
    run_path = output / "run.json"
    run_path.write_text(json.dumps(run_record, indent=2, allow_nan=False) + "\n")
    order = (
        torch.randperm(
            train_count, generator=torch.Generator().manual_seed(sampling_seed)
        ).numpy()
        if config.training.max_steps is None
        else None
    )
    sample_rng = random.Random(sampling_seed)
    logger.info(
        "Starting %d updates (batch %d, pool %d, microbatch %d, sampling=%s, "
        "seed=%d, sampling_seed=%d%s); output: %s",
        steps,
        options.batch_size,
        alignment.pool_proteins,
        options.microbatch_size,
        options.sampling_policy,
        config.seed,
        sampling_seed,
        f", max_steps={options.max_steps}" if options.max_steps is not None else "",
        output,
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
        latest_validation_mlm: float | None = None
        progress.set_description_str("Validating (initial)")
        validation_started = time.perf_counter()
        initial_validation = validation_mlm(
            model,
            validation,
            config.seed,
            device,
            vocabulary=vocabulary,
            mlm=config.mlm,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        initial_row = {
            "step": 0,
            "validation": initial_validation,
            "validation_seconds": time.perf_counter() - validation_started,
            **gpu_memory_metrics(device),
        }
        local_metrics.log("validation", initial_row)
        log_wandb(wandb_metrics(initial_row), step=initial_row["step"], device=device)
        latest_validation_mlm = initial_validation["mlm"]
        progress.set_description_str("Post-training")
        progress.set_postfix({"val_mlm": f"{latest_validation_mlm:.4f}"}, refresh=False)
        for step in range(steps):
            begin = time.perf_counter()
            data_target_begin = begin
            if order is None:
                if options.sampling_policy == "cluster_balanced":
                    assert source.training_clusters is not None
                    indices = sample_cluster_balanced_indices(
                        source.training_clusters, options.batch_size, sample_rng
                    )
                else:
                    indices = sample_training_indices(
                        train_count, options.batch_size, sample_rng
                    )
            else:
                indices = order[
                    step * options.batch_size : (step + 1) * options.batch_size
                ]
            rows = source.training_records(indices)
            step_record_ids = [row.id for row in rows]
            step_cluster_ids = source.training_cluster_ids(indices)
            seen_record_ids.update(step_record_ids)
            if step_cluster_ids is not None:
                has_cluster_trace = True
                seen_cluster_ids.update(step_cluster_ids)
            record_trace.log(
                step + 1,
                step_record_ids,
                cluster_ids=step_cluster_ids,
            )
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
            student_backward_seconds = time.perf_counter() - student_backward_begin
            step_seconds = time.perf_counter() - begin
            row = {
                "step": step + 1,
                **metrics,
                "gradient_norm": float(norm),
                "step_seconds": step_seconds,
                "teacher_collation_seconds": teacher_collation_seconds,
                "student_backward_seconds": student_backward_seconds,
                "encoder_lr": options.encoder_lr,
                "head_lr": options.head_lr,
                "sampled_proteins": (step + 1) * options.batch_size,
                "unique_sampled_proteins": len(seen_record_ids),
                **(
                    {"unique_sampled_clusters": len(seen_cluster_ids)}
                    if has_cluster_trace
                    else {}
                ),
                "processed_residues": processed_residues,
                "proteins_per_second": options.batch_size / step_seconds,
                "residues_per_second": int(metrics["aligned_residues"]) / step_seconds,
                **gpu_memory_metrics(device),
            }
            local_metrics.log("train", row)
            if (step + 1) % options.validation_interval == 0 or step + 1 == steps:
                progress.set_description_str(f"Validating (step {step + 1})")
                validation_started = time.perf_counter()
                row["validation"] = validation_mlm(
                    model,
                    validation,
                    config.seed,
                    device,
                    vocabulary=vocabulary,
                    mlm=config.mlm,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                row["validation_seconds"] = time.perf_counter() - validation_started
                local_metrics.log(
                    "validation",
                    {
                        "step": step + 1,
                        "validation": row["validation"],
                        "validation_seconds": row["validation_seconds"],
                        **gpu_memory_metrics(device),
                    },
                )
            final_training_metrics = {
                key: row[key] for key in ("mlm", "latent", "total")
            }
            if "validation" in row:
                final_validation_metrics = row["validation"]
                latest_validation_mlm = row["validation"]["mlm"]
            log_wandb(wandb_metrics(row), step=row["step"], device=device)
            postfix = {
                key: f"{row[key]:.4f}"
                for key in ("total", "mlm", "latent")
                if key in row
            }
            if latest_validation_mlm is not None:
                postfix["val_mlm"] = f"{latest_validation_mlm:.4f}"
            progress.set_description_str("Post-training")
            progress.set_postfix(postfix, refresh=False)
            progress.update(row["step"] - progress.n)
            del batches
        progress.set_description_str("Exporting")
        export = export_student(model, checkpoint, output)
        run_record["checkpoint"] = {
            "path": str(export),
            "selection": (
                "final_after_configured_steps"
                if options.max_steps is not None
                else "final_after_one_epoch"
            ),
        }
        run_record["results"] = {
            "training": {
                "steps": steps,
                "proteins": train_count,
                "sampled_proteins": steps * options.batch_size,
                "unique_sampled_proteins": len(seen_record_ids),
                "unique_sampled_clusters": (
                    len(seen_cluster_ids) if has_cluster_trace else None
                ),
                "residues": processed_residues,
                "records_not_used_in_full_pass": (
                    omitted_records if options.max_steps is None else None
                ),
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
