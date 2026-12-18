"""Multi-epoch MLM plus latent-alignment lifecycle, diagnostics and native export."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from contextlib import ExitStack
from itertools import islice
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
from modules.post_train.src.model.lora import add_lora
from modules.post_train.src.model.miae import MiAEEncoder
from modules.post_train.src.model.tokenization import Vocabulary, load_vocabulary
from modules.post_train.src.trainers.latent_alignment import (
    cached_backward,
    gradient_norms,
    make_optimizer,
    validate,
)
from modules.post_train.src.utils.seed import capture_rng, restore_rng, seed_everything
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
    if output.exists() and config.resume_from is None:
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    if config.resume_from is not None and not output.is_dir():
        raise FileNotFoundError(
            "Resuming requires the original output directory to exist."
        )
    device = resolve_device(config.training.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "No CUDA GPU is available. Run on a GPU allocation or explicitly "
            "set training.device=cpu for bounded checks."
        )
    run_path = output / "run.json"
    logger.info("Loading dataset: %s", config.dataset.path)
    source = load_data_source(config.dataset)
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


def _setup_model(
    config: PostTrainingConfig,
    source: DataSource,
    device: torch.device,
    checkpoint: Path,
    teacher_checkpoint: Path | None,
) -> tuple[AlignmentModel, Vocabulary, MiAEEncoder | None]:
    seed_everything(
        config.training_seed if config.training_seed is not None else config.seed
    )
    logger.info("Loading student checkpoint: %s", checkpoint)
    vocabulary = load_vocabulary(checkpoint, residues=source.residues)
    student = load_student(
        checkpoint,
        device,
        trust_remote_code=config.student.trust_remote_code,
        required_positions=source.required_positions,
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
    structural_encoder = (
        MiAEEncoder(teacher_checkpoint, device)
        if teacher_checkpoint is not None
        else None
    )
    if structural_encoder is not None:
        teacher_dim = structural_encoder.embedding_dim
    else:
        assert source.prepared is not None
        teacher_dim = source.prepared.embedding_spec.dimension
    model = AlignmentModel(student, config.alignment, teacher_dim=teacher_dim).to(
        device
    )
    return model, vocabulary, structural_encoder


def _export_checkpoint(
    model: AlignmentModel,
    checkpoint: Path,
    output: Path,
    epoch: int,
    step: int,
    validation: dict[str, Any],
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "step": step,
        "path": str(export_student(model, checkpoint, output)),
        "validation": validation,
    }


def _checkpoint_state(
    path: Path,
    model: AlignmentModel,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    step: int,
    stream_epoch: int,
    stream_position: int,
    stream_state: dict[str, Any],
    trace_offset: int | None,
    training_seed: int,
    sampling_seed: int,
    config_signature: dict[str, Any],
) -> None:
    state = {
        "version": 1,
        "step": step,
        "stream_epoch": stream_epoch,
        "stream_position": stream_position,
        "stream": stream_state,
        "trace_offset": trace_offset,
        "training_seed": training_seed,
        "sampling_seed": sampling_seed,
        "config": config_signature,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": capture_rng(device),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def _compatible_config(config: PostTrainingConfig) -> dict[str, Any]:
    value = config.model_dump(mode="json")
    value.pop("resume_from")
    value.pop("output_dir")
    value["training"].pop("max_steps")
    value["training"].pop("epochs")
    value["training"].pop("checkpoint_steps")
    return value


def _verify_epoch_trace(
    path: Path, first_step: int, last_step: int, expected_records: int
) -> dict[str, int]:
    records: set[str] = set()
    count = 0
    with path.open(encoding="utf-8") as trace:
        for line in trace:
            step, _, record_id = json.loads(line)
            if first_step <= step <= last_step:
                count += 1
                records.add(record_id)
    if count != expected_records or len(records) != expected_records:
        raise ValueError(
            "Training record trace failed full-pass coverage: "
            f"{count} draws, {len(records)} unique IDs, expected {expected_records}."
        )
    return {"records": count, "unique_records": len(records)}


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
    validation = source.validation
    train_count = source.train_count
    logger.info(
        "Dataset ready: %d training proteins, %d validation proteins",
        train_count,
        len(validation),
    )
    steps_per_epoch = math.ceil(train_count / options.batch_size)
    dropped = 0
    checkpoint = config.student.checkpoint.expanduser().resolve(strict=True)
    input_roots = [checkpoint]
    if source.root is not None:
        input_roots.append(source.root)
    teacher_checkpoint = (
        config.teacher.checkpoint.expanduser().resolve(strict=True)
        if source.pool is not None and config.teacher.checkpoint is not None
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
    model, vocabulary, structural_encoder = _setup_model(
        config, source, device, checkpoint, teacher_checkpoint
    )
    optimizer = make_optimizer(model, options)
    training_seed = (
        config.training_seed if config.training_seed is not None else config.seed
    )
    sampling_seed = (
        config.sampling_seed if config.sampling_seed is not None else config.seed
    )
    seed_everything(training_seed)
    if config.resume_from is None:
        output.mkdir(parents=True, exist_ok=False)
    else:
        output.mkdir(parents=True, exist_ok=True)
    resolved = config.model_dump(mode="json")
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
        "hub_revision": source.hub_revision,
        "dataset_metadata": source.metadata,
        "student_checkpoint": str(checkpoint),
        "sampling": (
            "buffered_shuffle" if source.pool is not None else "uniform_shuffle"
        ),
        "seeds": {
            "training": training_seed,
            "sampling": sampling_seed,
        },
    }
    if source.prepared is not None:
        provenance["manifest"] = str(source.prepared.manifest)
    if teacher_checkpoint is not None:
        provenance["structural_teacher"] = {"checkpoint": str(teacher_checkpoint)}
    run_path = output / "run.json"
    config_signature = _compatible_config(config)
    resume_state: dict[str, Any] | None = None
    if config.resume_from is None:
        run_record: dict[str, Any] = {
            "status": "running",
            "config": resolved,
            "provenance": provenance,
            "checkpoints": [],
        }
        run_path.write_text(json.dumps(run_record, indent=2, allow_nan=False) + "\n")
    else:
        resume_path = config.resume_from.expanduser().resolve(strict=True)
        if resume_path.is_dir():
            resume_path = resume_path / "training_state.pt"
        resume_state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume_state.get("version") != 1:
            raise ValueError("Unsupported or incomplete training-state checkpoint.")
        if resume_state.get("config") != config_signature:
            raise ValueError("Resume config differs from the saved training run.")
        if not run_path.is_file():
            raise FileNotFoundError(f"Missing run manifest for resume: {run_path}")
        run_record = json.loads(run_path.read_text())
        run_record["checkpoints"] = [
            item
            for item in run_record.get("checkpoints", [])
            if Path(item["path"]) != output / "amplify"
        ]
        run_record.pop("checkpoint", None)
        run_record["config"] = resolved
        run_record["status"] = "running"
        run_record["resume_from"] = str(resume_path)
        model.load_state_dict(resume_state["model"], strict=True)
        optimizer.load_state_dict(resume_state["optimizer"])
        if (
            resume_state.get("training_seed") != training_seed
            or resume_state.get("sampling_seed") != sampling_seed
        ):
            raise ValueError("Resume seeds differ from the saved training run.")
        restore_rng(resume_state["rng"], device)
        run_path.write_text(json.dumps(run_record, indent=2, allow_nan=False) + "\n")

    steps = options.max_steps or options.epochs * steps_per_epoch
    epochs = math.ceil(steps / steps_per_epoch)
    start_step = int(resume_state["step"]) if resume_state is not None else 0
    if start_step > steps:
        raise ValueError("training.max_steps is below the saved optimizer step.")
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
        return validate(
            model,
            validation,
            training_seed,
            device,
            vocabulary=vocabulary,
            mlm=config.mlm,
            pool_proteins=alignment.pool_proteins,
            microbatch_size=options.microbatch_size,
            anchor_chunk_size=options.anchor_chunk_size,
            structural_encoder=structural_encoder,
        )

    final_training_metrics: dict[str, Any] = {}
    final_validation_metrics: dict[str, Any] = {}
    verified_passes: list[dict[str, int]] = list(
        run_record.get("results", {}).get("training", {}).get("verified_passes", [])
    )
    started = time.perf_counter()
    model.train()
    trace_path = output / "record_trace.jsonl"
    trace_offset: int | None = None
    if options.trace_records:
        if resume_state is not None:
            trace_offset = resume_state.get("trace_offset")
            if trace_offset is None:
                raise ValueError("Resume checkpoint has no record-trace position.")
            if not trace_path.is_file() or trace_path.stat().st_size < trace_offset:
                raise ValueError(
                    "Record trace is missing or shorter than the checkpoint."
                )
            with trace_path.open("r+b") as trace:
                trace.truncate(trace_offset)
        else:
            trace_offset = 0
    with (
        ExitStack() as streams,
        wandb_run(config, output, resolved, device),
        tqdm(
            total=steps - start_step,
            desc="Starting",
            unit="update",
            dynamic_ncols=True,
        ) as progress,
    ):
        latest_validation: dict[str, str] = {}
        if resume_state is None:
            progress.set_description_str("Validating (initial)")
            initial_validation = validate_model()
            initial_row: dict[str, Any] = {"step": 0, "validation": initial_validation}
            log_wandb(
                wandb_metrics(initial_row), step=initial_row["step"], device=device
            )
            latest_validation = {
                f"val_{key}": f"{initial_validation[key]:.4f}"
                for key in ("mlm", "latent")
            }
        progress.set_description_str("Post-training")
        progress.set_postfix(latest_validation, refresh=False)
        records = None
        stream_epoch = (
            int(resume_state["stream_epoch"]) if resume_state is not None else -1
        )
        stream_position = (
            int(resume_state["stream_position"]) if resume_state is not None else 0
        )
        trace = (
            streams.enter_context(trace_path.open("a", encoding="utf-8"))
            if options.trace_records
            else None
        )
        for step in range(start_step, steps):
            begin = time.perf_counter()
            epoch = step // steps_per_epoch
            if records is None or stream_epoch != epoch:
                if records is not None:
                    records.close()
                stream_state = (
                    resume_state["stream"]
                    if resume_state is not None
                    and epoch == int(resume_state["stream_epoch"])
                    else None
                )
                records = source.training_stream(
                    (sampling_seed + epoch) % 2**32,
                    options.shuffle_buffer_size,
                    torch.Generator().manual_seed((sampling_seed + epoch) % 2**32),
                    stream_state,
                )
                streams.callback(records.close)
                stream_epoch = epoch
                stream_position = int(getattr(records, "position", 0))
            assert records is not None
            expected_batch = min(options.batch_size, train_count - stream_position)
            rows = list(islice(records, expected_batch))
            if len(rows) != expected_batch:
                raise ValueError(
                    "Training stream ended before the expected epoch size."
                )
            if trace is not None:
                trace.writelines(
                    json.dumps([step + 1, index, row.id]) + "\n"
                    for index, row in enumerate(rows)
                )
            stream_position += len(rows)
            microbatches = [
                rows[micro : micro + options.microbatch_size]
                for micro in range(0, len(rows), options.microbatch_size)
            ]
            batches = [
                collate_records(
                    microbatch,
                    torch.Generator().manual_seed(
                        training_seed + step * 1000003 + index
                    ),
                    device,
                    vocabulary=vocabulary,
                    mlm=config.mlm,
                    structural_encoder=structural_encoder,
                )
                for index, microbatch in enumerate(microbatches)
            ]
            del rows
            optimizer.zero_grad(set_to_none=True)
            metrics: dict[str, Any] = dict(
                cached_backward(
                    model,
                    batches,
                    math.ceil(alignment.pool_proteins / options.microbatch_size),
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
            epoch_end = stream_position == train_count
            last_step = step + 1 == steps
            scheduled_checkpoint = (step + 1) in options.checkpoint_steps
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
                row["logit_bias"] = float(model.logit_bias)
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
            postfix: dict[str, str] = {
                key: f"{row[key]:.4f}"
                for key in ("total", "mlm", "latent")
                if key in row
            }
            postfix.update(latest_validation)
            progress.set_description_str("Post-training")
            progress.set_postfix(postfix, refresh=False)
            progress.update(1)
            del batches
            if scheduled_checkpoint or epoch_end or last_step:
                if trace is not None:
                    trace.flush()
                    trace_offset = trace.tell()
                if epoch_end and trace is not None:
                    first_step = epoch * steps_per_epoch + 1
                    last_epoch_step = epoch * steps_per_epoch + steps_per_epoch
                    if not any(item["epoch"] == epoch + 1 for item in verified_passes):
                        coverage = _verify_epoch_trace(
                            trace_path,
                            first_step,
                            last_epoch_step,
                            train_count,
                        )
                        verified_passes.append({"epoch": epoch + 1, **coverage})
                if scheduled_checkpoint:
                    checkpoint_dir = output / f"step_{step + 1}"
                elif last_step:
                    checkpoint_dir = output
                else:
                    checkpoint_dir = output / f"epoch_{epoch + 1}"
                if scheduled_checkpoint or epoch_end and not last_step:
                    run_record["checkpoints"].append(
                        _export_checkpoint(
                            model,
                            checkpoint,
                            checkpoint_dir,
                            epoch + 1,
                            step + 1,
                            row["validation"],
                        )
                    )
                state_path = (
                    checkpoint_dir / "training_state.pt"
                    if checkpoint_dir != output
                    else output / "training_state.pt"
                )
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                _checkpoint_state(
                    state_path,
                    model,
                    optimizer,
                    device,
                    step=step + 1,
                    stream_epoch=epoch,
                    stream_position=stream_position,
                    trace_offset=trace_offset,
                    training_seed=training_seed,
                    sampling_seed=sampling_seed,
                    stream_state=records.state_dict(),
                    config_signature=config_signature,
                )
                if scheduled_checkpoint or epoch_end and not last_step:
                    run_record["checkpoints"][-1]["training_state"] = str(state_path)
                run_path.write_text(
                    json.dumps(run_record, indent=2, allow_nan=False) + "\n"
                )
                model.train()
        progress.set_description_str("Exporting")
        final_checkpoint = _export_checkpoint(
            model, checkpoint, output, epochs, steps, final_validation_metrics
        )
        _checkpoint_state(
            output / "training_state.pt",
            model,
            optimizer,
            device,
            step=steps,
            stream_epoch=stream_epoch,
            stream_position=stream_position,
            trace_offset=trace_offset,
            training_seed=training_seed,
            sampling_seed=sampling_seed,
            stream_state=records.state_dict(),
            config_signature=config_signature,
        )
        final_checkpoint["training_state"] = str(output / "training_state.pt")
        export = final_checkpoint["path"]
        run_record["checkpoint"] = {
            "path": export,
            "selection": (
                f"final_after_{epochs}_epochs"
                if options.max_steps is None
                else f"final_after_{steps}_steps"
            ),
        }
        run_record["checkpoints"].append(final_checkpoint)
        run_record["results"] = {
            "training": {
                "steps": steps,
                "epochs": epochs,
                "proteins": train_count,
                "dropped_proteins_per_epoch": dropped,
                "residues": source.train_residues,
                "verified_passes": verified_passes,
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
