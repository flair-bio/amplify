"""Local training metrics and optional Weights & Biases reporting."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any, Self, cast

import torch

from modules.post_train.src.config import PostTrainingConfig
from modules.post_train.src.trainers.latent_alignment import capture_rng, restore_rng


class LocalMetrics:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._stream: IO[str] | None = None
        self._started = time.perf_counter()

    def __enter__(self) -> Self:
        self._stream = self.path.open("x", encoding="utf-8")
        self._started = time.perf_counter()
        return self

    def log(self, event: str, row: dict[str, Any]) -> None:
        if self._stream is None:
            raise RuntimeError("Local metrics must be opened before logging.")
        payload = {
            **row,
            "event": event,
            "elapsed_seconds": time.perf_counter() - self._started,
        }
        line = json.dumps(payload, allow_nan=False)
        self._stream.write(line + "\n")
        self._stream.flush()

    def __exit__(self, *_: object) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None


class RecordTrace:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._stream: IO[str] | None = None

    def __enter__(self) -> Self:
        self._stream = self.path.open("x", encoding="utf-8")
        return self

    def log(
        self,
        step: int,
        record_ids: list[str],
        *,
        cluster_ids: list[str] | None = None,
    ) -> None:
        if self._stream is None:
            raise RuntimeError("Record trace must be opened before logging.")
        payload: dict[str, Any] = {
            "step": step,
            "record_ids": record_ids,
        }
        if cluster_ids is not None:
            payload["cluster_ids"] = cluster_ids
        self._stream.write(json.dumps(payload, allow_nan=False) + "\n")
        self._stream.flush()

    def __exit__(self, *_: object) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None


def gpu_memory_metrics(device: torch.device) -> dict[str, int]:
    if device.type != "cuda":
        return {}
    return {
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def wandb_metrics(row: dict[str, Any]) -> dict[str, float | int]:
    result: dict[str, float | int] = {}

    def flatten(prefix: str, values: Any) -> None:
        if isinstance(values, dict):
            for key, value in values.items():
                flatten(f"{prefix}/{key}", value)
        elif isinstance(values, (int, float)):
            result[prefix] = values

    for key, value in row.items():
        if key != "step":
            flatten("validation" if key == "validation" else f"train/{key}", value)
    return result


def log_wandb(
    metrics: dict[str, Any], *, step: int | None = None, device: torch.device
) -> None:
    """Log metrics to an active W&B run, or do nothing if there isn't one."""
    try:
        import wandb
    except ImportError:
        return
    wandb_api = cast(Any, wandb)
    if wandb_api.run is not None:
        state = capture_rng(device)
        try:
            wandb_api.log(metrics, step=step)
        finally:
            restore_rng(state, device)


@contextmanager
def wandb_run(
    config: PostTrainingConfig,
    output: Path,
    resolved: dict[str, Any],
    device: torch.device,
) -> Iterator[None]:
    tracker = None
    options = config.wandb
    if options.enabled:
        state = capture_rng(device)
        try:
            import wandb

            tracker = wandb.init(
                project=options.project,
                entity=options.entity,
                name=options.run_name or output.name,
                tags=options.tags,
                config=resolved,
                settings=wandb.Settings(disable_code=True, disable_git=True),
            )
        finally:
            restore_rng(state, device)
    try:
        yield
    except BaseException:
        if tracker is not None:
            tracker.finish(exit_code=1)
        raise
    else:
        if tracker is not None:
            tracker.finish(exit_code=0)
