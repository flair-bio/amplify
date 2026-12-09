"""Read-only streaming access to the released backbone Parquet shards."""

from __future__ import annotations

import random
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray

from modules.post_train.src.config import DatasetConfig

VALID_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")
ROW_COLUMNS = ["id", "sequence", "length", "coordinates", "ptm", "mean_plddt"]


@dataclass(frozen=True)
class BackboneRecord:
    id: str
    sequence: str
    coordinates: NDArray[np.float32]
    source: str = "atlas"


def _record(row: dict[str, Any]) -> BackboneRecord:
    identifier, sequence, length = row["id"], row["sequence"], row["length"]
    if (
        not isinstance(identifier, str)
        or not identifier
        or not isinstance(sequence, str)
        or len(sequence) != length
        or not sequence
        or not set(sequence) <= VALID_RESIDUES
    ):
        raise ValueError(f"{identifier!r}: invalid backbone sequence or length.")
    try:
        coordinates = (
            np.frombuffer(row["coordinates"], dtype="<f4").reshape(length, 3, 3).copy()
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"{identifier}: invalid backbone coordinates.") from error
    if not np.isfinite(coordinates).all():
        raise ValueError(f"{identifier}: nonfinite backbone coordinates.")
    return BackboneRecord(identifier, sequence, coordinates)


class BackbonePool:
    def __init__(self, config: DatasetConfig) -> None:
        root = Path(config.path).expanduser()
        self.root: Path | None = None
        self.hub_revision: str | None = None
        self.fs: Any = None
        if root.is_dir():
            if config.revision is not None:
                raise ValueError("dataset.revision applies only to Hub datasets.")
            self.root = root.resolve()
            shards = self.root / "shards"
            self.files = {
                split: [str(path) for path in sorted(shards.glob(f"{split}-*.parquet"))]
                for split in ("train", "validation")
            }
        elif root.exists():
            raise NotADirectoryError(f"Dataset path is not a directory: {root}")
        elif root.is_absolute() or config.path.startswith((".", "~")):
            raise FileNotFoundError(f"Dataset directory does not exist: {root}")
        else:
            from huggingface_hub import HfApi, HfFileSystem

            self.hub_revision = (
                HfApi().dataset_info(config.path, revision=config.revision).sha
            )
            if not self.hub_revision:
                raise ValueError("Could not resolve the Hub dataset revision.")
            self.fs = HfFileSystem()
            prefix = f"datasets/{config.path}@{self.hub_revision}/shards"
            self.files = {
                split: sorted(self.fs.glob(f"{prefix}/{split}-*.parquet"))
                for split in ("train", "validation")
            }
        if not all(self.files.values()):
            raise ValueError("Expected train and validation Parquet shards.")

        self.min_ptm = config.min_ptm
        self.min_mean_plddt = config.min_mean_plddt
        self.validation = [
            _record(row) for row in self._rows(self.files["validation"], ROW_COLUMNS)
        ]
        if not self.validation:
            raise ValueError("The validation split is empty.")
        self.train_count = 0
        self.total_train_count = 0
        self.train_residues = 0
        self.max_length = max(len(row.sequence) for row in self.validation)
        columns = ["length"]
        if self.min_ptm is not None:
            columns.append("ptm")
        if self.min_mean_plddt is not None:
            columns.append("mean_plddt")
        for batch in self._batches(self.files["train"], columns, batch_size=8192):
            lengths = np.asarray(batch["length"].to_numpy(), dtype=np.int64)
            self.total_train_count += len(lengths)
            eligible = np.ones(len(lengths), dtype=bool)
            if self.min_ptm is not None:
                eligible &= (
                    np.asarray(batch["ptm"].to_numpy(), dtype=float) >= self.min_ptm
                )
            if self.min_mean_plddt is not None:
                eligible &= (
                    np.asarray(batch["mean_plddt"].to_numpy(), dtype=float)
                    >= self.min_mean_plddt
                )
            lengths = lengths[eligible]
            if len(lengths):
                if (lengths <= 0).any():
                    raise ValueError("Backbone lengths must be positive.")
                self.train_count += len(lengths)
                self.train_residues += int(lengths.sum())
                self.max_length = max(self.max_length, int(lengths.max()))
        if not self.train_count:
            raise ValueError("No training proteins remain after quality filtering.")

    def _batches(
        self, files: list[str], columns: list[str], *, batch_size: int
    ) -> Generator[Any, None, None]:
        for path in files:
            with (
                self.fs.open(path, "rb") if self.fs is not None else open(path, "rb")
            ) as stream:
                parquet = pq.ParquetFile(stream)
                try:
                    yield from parquet.iter_batches(
                        batch_size=batch_size, columns=columns, use_threads=False
                    )
                finally:
                    parquet.close()

    def _rows(
        self, files: list[str], columns: list[str]
    ) -> Generator[dict[str, Any], None, None]:
        batches = self._batches(files, columns, batch_size=128)
        try:
            for batch in batches:
                yield from batch.to_pylist()
        finally:
            batches.close()

    def _eligible(self, row: dict[str, Any]) -> bool:
        for name, threshold in (
            ("ptm", self.min_ptm),
            ("mean_plddt", self.min_mean_plddt),
        ):
            if threshold is not None:
                value = row[name]
                if value is None or not np.isfinite(value) or value < threshold:
                    return False
        return True

    def training_records(self, seed: int, buffer_size: int) -> Iterator[BackboneRecord]:
        rng = random.Random(seed)
        files = self.files["train"].copy()
        rng.shuffle(files)
        rows = self._rows(files, ROW_COLUMNS)
        eligible = filter(self._eligible, rows)
        try:
            buffer = list(islice(eligible, buffer_size))
            while buffer:
                index = rng.randrange(len(buffer))
                row = buffer[index]
                replacement = next(eligible, None)
                if replacement is None:
                    buffer.pop(index)
                else:
                    buffer[index] = replacement
                yield _record(row)
        finally:
            rows.close()
