"""Streaming loader for sharded precomputed embedding Parquet datasets.

Expected directory (local or Hugging Face Hub):
    <root>/
      dataset.json                  # optional metadata for run provenance
      train/part-*.parquet
      validation/part-*.parquet

Each row is one protein with required columns:
    order_index  int64                            frozen global order
    id           string
    source       string
    split        string                           "train" or "validation"
    sequence     large_string | string
    length       int32 | int64
    embeddings   list<fixed_size_list<float32, D>>
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from modules.post_train.src.config import DatasetConfig
from modules.post_train.src.dataset.manifest import PreparedDataset, load_dataset

METADATA_COLUMNS = ("order_index", "id", "source", "split", "sequence", "length")
READ_COLUMNS = ("id", "source", "sequence", "length", "embeddings")
REQUIRED_COLUMNS = (*METADATA_COLUMNS, "embeddings")


@dataclass(frozen=True)
class ShardedRecord:
    id: str
    sequence: str
    source: str
    embeddings: NDArray[np.float32]


def _is_string_type(arrow_type: pa.DataType) -> bool:
    return pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type)


def _embedding_dim(schema: pa.Schema, path: str) -> int:
    missing = [name for name in REQUIRED_COLUMNS if name not in schema.names]
    if missing:
        raise ValueError(f"{path}: missing required Parquet columns: {missing}.")
    if not pa.types.is_integer(schema.field("order_index").type):
        raise ValueError(f"{path}: order_index must be an integer column.")
    if not pa.types.is_integer(schema.field("length").type):
        raise ValueError(f"{path}: length must be an integer column.")
    for name in ("id", "source", "split", "sequence"):
        if not _is_string_type(schema.field(name).type):
            raise ValueError(f"{path}: {name} must be a string column.")
    emb_type = schema.field("embeddings").type
    if not (pa.types.is_list(emb_type) or pa.types.is_large_list(emb_type)):
        raise ValueError(
            f"{path}: embeddings must be list<fixed_size_list<float32, D>>."
        )
    inner = emb_type.value_type
    if (
        not pa.types.is_fixed_size_list(inner)
        or inner.value_type != pa.float32()
        or inner.list_size < 1
    ):
        raise ValueError(
            f"{path}: embeddings must be list<fixed_size_list<float32, D>>."
        )
    return int(inner.list_size)


def _extract_embeddings(
    array: pa.Array, index: int, length: int, dimension: int, record_id: str
) -> NDArray[np.float32]:
    start = int(array.offsets[index].as_py())
    stop = int(array.offsets[index + 1].as_py())
    if stop - start != length:
        raise ValueError(
            f"{record_id}: expected {length} residue embeddings, got {stop - start}."
        )
    sub = array.values.slice(start, length)
    if sub.null_count or sub.values.null_count:
        raise ValueError(f"{record_id}: embeddings contain null values.")
    values = (
        sub.flatten()
        .to_numpy(zero_copy_only=False)
        .reshape(length, dimension)
        .copy()
    )
    if (
        values.dtype != np.float32
        or values.shape != (length, dimension)
        or not np.isfinite(values).all()
        or not np.all(np.any(values != 0, axis=1))
    ):
        raise ValueError(
            f"{record_id}: expected finite, nonzero float32[{length},{dimension}] targets."
        )
    return values


class ShardedDataset:
    def __init__(
        self,
        files: dict[str, list[str]],
        *,
        root: Path | None,
        hub_revision: str | None,
        metadata: dict[str, Any],
        fs: Any = None,
    ) -> None:
        if not files.get("train") or not files.get("validation"):
            raise ValueError(
                "Expected nonempty train/part-*.parquet and validation/part-*.parquet shards."
            )
        self.files = files
        self.root = root
        self.hub_revision = hub_revision
        self.metadata = metadata
        self.fs = fs

        dimensions: set[int] = set()
        for split in ("train", "validation"):
            for path in self.files[split]:
                with self._open(path) as stream:
                    parquet = pq.ParquetFile(stream)
                    try:
                        dimensions.add(_embedding_dim(parquet.schema_arrow, path))
                    finally:
                        parquet.close()
        if len(dimensions) != 1:
            raise ValueError(
                f"Inconsistent embedding dimensions across shards: {sorted(dimensions)}."
            )
        self.embedding_dim = dimensions.pop()

        ids: set[str] = set()
        train_sequences: set[str] = set()
        val_sequences: set[str] = set()
        residues: set[str] = set()
        max_length = 0
        train_count = 0
        train_residues = 0
        val_count = 0
        for split in ("train", "validation"):
            last_order: int | None = None
            for path in self.files[split]:
                for batch in self._iter_batches(path, list(METADATA_COLUMNS), 8192):
                    if any(batch[col].null_count for col in METADATA_COLUMNS):
                        raise ValueError(f"{path}: null value in required metadata column.")
                    orders = batch["order_index"].to_pylist()
                    row_ids = batch["id"].to_pylist()
                    sources = batch["source"].to_pylist()
                    splits = batch["split"].to_pylist()
                    sequences = batch["sequence"].to_pylist()
                    lengths = batch["length"].to_pylist()
                    for order, rid, src, row_split, seq, length in zip(
                        orders, row_ids, sources, splits, sequences, lengths, strict=True
                    ):
                        if not rid or not src:
                            raise ValueError(f"{path}: empty id or source.")
                        if rid in ids:
                            raise ValueError(f"Duplicate protein ID across shards: {rid}.")
                        ids.add(rid)
                        if row_split != split:
                            raise ValueError(
                                f"{rid}: expected split={split!r}, got {row_split!r}."
                            )
                        if last_order is not None and order <= last_order:
                            raise ValueError(
                                f"{rid}: order_index must be strictly increasing across {split} shards."
                            )
                        last_order = order
                        if length < 1 or len(seq) != length or not re.fullmatch(r"[A-Z]+", seq):
                            raise ValueError(
                                f"{rid}: expected a nonempty uppercase sequence matching length."
                            )
                        residues.update(seq)
                        max_length = max(max_length, length)
                        if split == "train":
                            if seq in train_sequences:
                                raise ValueError("Training sequences must be distinct.")
                            train_sequences.add(seq)
                            train_count += 1
                            train_residues += length
                        else:
                            val_sequences.add(seq)
                            val_count += 1
        if not train_count or not val_count:
            raise ValueError("Require nonempty train and validation splits.")
        if train_sequences & val_sequences:
            raise ValueError("Require sequence-disjoint train and validation splits.")

        self.train_count = train_count
        self.train_residues = train_residues
        self.val_count = val_count
        self.max_length = max_length
        self.residues = residues

    def _open(self, path: str) -> Any:
        return self.fs.open(path, "rb") if self.fs is not None else open(path, "rb")

    def _iter_batches(
        self, path: str, columns: list[str], batch_size: int
    ) -> Generator[pa.RecordBatch, None, None]:
        with self._open(path) as stream:
            parquet = pq.ParquetFile(stream)
            try:
                yield from parquet.iter_batches(
                    batch_size=batch_size, columns=columns, use_threads=False
                )
            finally:
                parquet.close()

    def iter_split(
        self,
        split: str,
        *,
        batch_size: int = 128,
        shuffle_seed: int | None = None,
    ) -> Generator[ShardedRecord, None, None]:
        """Stream records from a split.

        When shuffle_seed is None, streams in the frozen shard/order_index order.
        When shuffle_seed is set (e.g., epochs > 1), shuffles shard order and
        within-batch row order deterministically.
        """
        files = list(self.files[split])
        rng = random.Random(shuffle_seed) if shuffle_seed is not None else None
        if rng is not None:
            rng.shuffle(files)
        for path in files:
            for batch in self._iter_batches(path, list(READ_COLUMNS), batch_size):
                emb_col = batch["embeddings"]
                if emb_col.null_count:
                    raise ValueError(f"{path}: null embedding row.")
                row_ids = batch["id"].to_pylist()
                sources = batch["source"].to_pylist()
                sequences = batch["sequence"].to_pylist()
                lengths = batch["length"].to_pylist()
                indices = list(range(len(row_ids)))
                if rng is not None:
                    rng.shuffle(indices)
                for idx in indices:
                    rid = row_ids[idx]
                    values = _extract_embeddings(
                        emb_col, idx, int(lengths[idx]), self.embedding_dim, rid
                    )
                    yield ShardedRecord(
                        id=rid,
                        sequence=sequences[idx],
                        source=sources[idx],
                        embeddings=values,
                    )

    @classmethod
    def from_local(cls, root: Path, manifest_file: str = "dataset.json") -> ShardedDataset:
        root = root.expanduser().resolve()
        files = {
            split: [str(p) for p in sorted((root / split).glob("part-*.parquet"))]
            for split in ("train", "validation")
        }
        metadata: dict[str, Any] = {"embedding_format": "sharded_parquet"}
        manifest_path = root / manifest_file
        if manifest_path.is_file():
            payload = json.loads(manifest_path.read_text())
            if isinstance(payload, dict):
                metadata = payload.get("metadata", payload)
        return cls(files, root=root, hub_revision=None, metadata=metadata)

    @classmethod
    def from_hub(
        cls,
        repo_id: str,
        *,
        revision: str | None = None,
        manifest_file: str = "dataset.json",
        sha: str | None = None,
        fs: Any = None,
    ) -> ShardedDataset:
        from huggingface_hub import HfApi, HfFileSystem

        if sha is None:
            sha = HfApi().dataset_info(repo_id, revision=revision).sha
        if not sha:
            raise ValueError("Could not resolve the Hub dataset revision.")
        fs = fs if fs is not None else HfFileSystem()
        prefix = f"datasets/{repo_id}@{sha}"
        files = {
            split: sorted(fs.glob(f"{prefix}/{split}/part-*.parquet"))
            for split in ("train", "validation")
        }
        metadata: dict[str, Any] = {"embedding_format": "sharded_parquet"}
        manifest_path = f"{prefix}/{manifest_file}"
        if fs.exists(manifest_path):
            with fs.open(manifest_path, "r") as stream:
                payload = json.load(stream)
            if isinstance(payload, dict):
                metadata = payload.get("metadata", payload)
        return cls(files, root=None, hub_revision=sha, metadata=metadata, fs=fs)


def load_data_source(config: DatasetConfig) -> PreparedDataset | ShardedDataset:
    """Auto-detect sharded Parquet (train/part-*.parquet) vs per-protein manifest."""
    root = Path(config.path).expanduser()
    if root.is_dir():
        if config.revision is not None:
            raise ValueError("dataset.revision applies only to Hub datasets.")
        if (root / "train").is_dir() and list((root / "train").glob("part-*.parquet")):
            return ShardedDataset.from_local(root, manifest_file=config.manifest_file)
        return load_dataset(config)
    if root.exists():
        raise NotADirectoryError(
            f"dataset.path must point to a dataset directory, not a file: {root}"
        )
    if root.is_absolute() or config.path.startswith((".", "~")):
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    from huggingface_hub import HfApi, HfFileSystem

    sha = HfApi().dataset_info(config.path, revision=config.revision).sha
    if not sha:
        raise ValueError("Could not resolve the Hub dataset revision.")
    fs = HfFileSystem()
    prefix = f"datasets/{config.path}@{sha}"
    if fs.glob(f"{prefix}/train/part-*.parquet"):
        return ShardedDataset.from_hub(
            config.path,
            revision=config.revision,
            manifest_file=config.manifest_file,
            sha=sha,
            fs=fs,
        )
    return load_dataset(config)
