"""Read-only streaming access to the released backbone Parquet shards."""

from __future__ import annotations

import random
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray

from modules.post_train.src.config import DatasetConfig

VALID_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")
ROW_COLUMNS = ["id", "sequence", "length", "coordinates"]


@dataclass(frozen=True)
class BackboneRecord:
    id: str
    sequence: str
    coordinates: NDArray[np.float32]
    source: str = "atlas"


class _BackboneTrainingStream(Iterator[BackboneRecord]):
    def __init__(
        self,
        pool: BackbonePool,
        seed: int,
        buffer_size: int,
        state: dict[str, Any] | None = None,
    ) -> None:
        if buffer_size < 1:
            raise ValueError("Shuffle buffer size must be positive.")
        self.pool = pool
        self.buffer_size = buffer_size
        if state is None:
            self.rng = random.Random(seed)
            self.files = pool.files["train"].copy()
            self.rng.shuffle(self.files)
            self.cursor = {"file": 0, "row_group": 0, "row": 0}
            self.buffer: list[BackboneRecord] = []
            self.position = 0
            self.initialized = False
        else:
            self.rng = random.Random()
            self.rng.setstate(state["rng"])
            self.files = list(state["files"])
            self.cursor = dict(state["cursor"])
            self.buffer = list(state["buffer"])
            self.position = int(state["position"])
            self.initialized = True
            if (
                sorted(self.files) != sorted(pool.files["train"])
                or self.position < 0
                or len(self.buffer) > buffer_size
            ):
                raise ValueError("Invalid backbone stream state.")
        self.source = pool._records_from(self.files, self.cursor)

    def __iter__(self) -> _BackboneTrainingStream:
        return self

    def __next__(self) -> BackboneRecord:
        if not self.initialized:
            while len(self.buffer) < self.buffer_size:
                try:
                    self.buffer.append(next(self.source))
                except StopIteration:
                    break
            self.initialized = True
        if not self.buffer:
            raise StopIteration
        index = self.rng.randrange(len(self.buffer))
        record = self.buffer[index]
        try:
            self.buffer[index] = next(self.source)
        except StopIteration:
            self.buffer.pop(index)
        self.position += 1
        return record

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "backbone_pool",
            "rng": self.rng.getstate(),
            "files": self.files,
            "cursor": dict(self.cursor),
            "buffer": self.buffer,
            "position": self.position,
        }

    def close(self) -> None:
        self.source.close()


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

        self.quality_filters = {
            name: threshold
            for name, threshold in (
                ("ptm", config.min_ptm),
                ("mean_plddt", config.min_mean_plddt),
            )
            if threshold is not None
        }
        self.validation = [
            _record(row) for row in self._rows(self.files["validation"], ROW_COLUMNS)
        ]
        if not self.validation:
            raise ValueError("The validation split is empty.")
        self.train_count = 0
        self.total_train_count = 0
        self.train_residues = 0
        self.max_length = max(len(row.sequence) for row in self.validation)
        columns = ["length", *self.quality_filters]
        for batch in self._batches(self.files["train"], columns, batch_size=8192):
            lengths = np.asarray(batch["length"].to_numpy(), dtype=np.int64)
            self.total_train_count += len(lengths)
            eligible = np.ones(len(lengths), dtype=bool)
            for name, threshold in self.quality_filters.items():
                values = np.asarray(
                    batch[name].to_numpy(zero_copy_only=False), dtype=float
                )
                eligible &= np.isfinite(values) & (values >= threshold)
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

    def _records_from(
        self, files: list[str], cursor: dict[str, int]
    ) -> Generator[BackboneRecord, None, None]:
        for file_index in range(cursor["file"], len(files)):
            path = files[file_index]
            with (
                self.fs.open(path, "rb") if self.fs is not None else open(path, "rb")
            ) as stream:
                parquet = pq.ParquetFile(stream)
                try:
                    first_group = (
                        cursor["row_group"] if file_index == cursor["file"] else 0
                    )
                    for row_group in range(first_group, parquet.num_row_groups):
                        group_rows = parquet.metadata.row_group(row_group).num_rows
                        start_row = (
                            cursor["row"]
                            if file_index == cursor["file"]
                            and row_group == cursor["row_group"]
                            else 0
                        )
                        if start_row > group_rows:
                            raise ValueError("Invalid backbone stream row position.")
                        row_index = 0
                        for batch in parquet.iter_batches(
                            batch_size=128,
                            row_groups=[row_group],
                            columns=[*ROW_COLUMNS, *self.quality_filters],
                            use_threads=False,
                        ):
                            for row in batch.to_pylist():
                                row_index += 1
                                if row_index <= start_row:
                                    continue
                                if row_index == group_rows:
                                    next_group = row_group + 1
                                    next_file = file_index
                                    if next_group == parquet.num_row_groups:
                                        next_file += 1
                                        next_group = 0
                                    cursor.update(
                                        file=next_file,
                                        row_group=next_group,
                                        row=0,
                                    )
                                else:
                                    cursor.update(
                                        file=file_index,
                                        row_group=row_group,
                                        row=row_index,
                                    )
                                if self._eligible(row):
                                    yield _record(row)
                        if row_index != group_rows:
                            raise ValueError(
                                "Backbone stream stopped within a row group."
                            )
                    cursor.update(file=file_index + 1, row_group=0, row=0)
                finally:
                    parquet.close()

    def _eligible(self, row: dict[str, Any]) -> bool:
        for name, threshold in self.quality_filters.items():
            value = row[name]
            if value is None or not np.isfinite(value) or value < threshold:
                return False
        return True

    def training_records(self, seed: int, buffer_size: int) -> Iterator[BackboneRecord]:
        yield from self.training_stream(seed, buffer_size)

    def training_stream(
        self,
        seed: int,
        buffer_size: int,
        state: dict[str, Any] | None = None,
    ) -> _BackboneTrainingStream:
        return _BackboneTrainingStream(self, seed, buffer_size, state)
