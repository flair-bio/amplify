"""Validated, on-demand access to the indexed N/CA/C backbone pool."""

from __future__ import annotations

import json
import sqlite3
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray

INDEX_SCHEMA = 2
BACKBONE_COLUMNS = ("id", "sequence", "residue_ids", "coordinates")
SPLITS = ("train", "validation", "excluded")
VALID_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")
PARQUET_CACHE_SIZE = 16


@dataclass(frozen=True)
class BackboneRecord:
    id: str
    sequence: str
    residue_ids: list[str] | None
    coordinates: NDArray[np.float32]
    source: str = "atlas"
    split: str = "train"


@dataclass(frozen=True)
class _Reference:
    rowid: int
    id: str
    shard: str
    row_group: int
    row_in_group: int
    length: int


class BackbonePool:
    def __init__(
        self,
        root: Path,
        index: sqlite3.Connection,
        train_rowids: NDArray[np.int64],
        validation: list[BackboneRecord],
        *,
        max_length: int,
        train_count: int,
        split_counts: dict[str, int],
        parquet_cache: OrderedDict[str, tuple[int, int, pq.ParquetFile]],
        shard_root: Path,
        manifest_path: Path,
        verify_mtime: bool,
    ) -> None:
        self.root = root
        self._index = index
        self.train_rowids = train_rowids
        self.validation = validation
        self.max_length = max_length
        self.train_count = train_count
        self.split_counts = split_counts
        self._parquet_cache = parquet_cache
        self._closed = False
        self.shard_root = shard_root
        self.manifest_path = manifest_path
        self.verify_mtime = verify_mtime

    def close(self) -> None:
        if self._closed:
            return
        for _, _, parquet in self._parquet_cache.values():
            parquet.close()
        self._parquet_cache.clear()
        self._index.close()
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def records(self, rowids: NDArray[np.int64] | list[int]) -> list[BackboneRecord]:
        values = [int(value) for value in rowids]
        if not values:
            return []
        if len(set(values)) != len(values):
            raise ValueError("A sampled training batch must not repeat records.")
        placeholders = ",".join("?" for _ in values)
        rows = self._index.execute(
            f"""
            SELECT p.rowid, p.id, p.shard, p.row_group, p.row_in_group, p.length
            FROM proteins p JOIN split.assignments s ON s.id=p.id
            WHERE p.rowid IN ({placeholders}) AND p.split='train' AND s.split='train'
            """,
            values,
        ).fetchall()
        if len(rows) != len(values):
            raise ValueError("A sampled record is missing from the validated index.")
        references = {
            reference.rowid: reference for reference in _read_references(rows)
        }
        return _load_rows(
            self.shard_root,
            self._index,
            [references[rowid] for rowid in values],
            parquet_cache=self._parquet_cache,
            verify_mtime=self.verify_mtime,
            split="train",
        )


def _read_references(rows: list[tuple[Any, ...]]) -> list[_Reference]:
    return [
        _Reference(
            rowid=int(row[0]),
            id=row[1],
            shard=row[2],
            row_group=int(row[3]),
            row_in_group=int(row[4]),
            length=int(row[5]),
        )
        for row in rows
    ]


def _load_rows(
    shard_root: Path,
    index: sqlite3.Connection,
    references: list[_Reference],
    *,
    parquet_cache: OrderedDict[str, tuple[int, int, pq.ParquetFile]],
    verify_mtime: bool,
    split: str,
) -> list[BackboneRecord]:
    groups: dict[tuple[str, int], list[_Reference]] = defaultdict(list)
    for reference in references:
        groups[(reference.shard, reference.row_group)].append(reference)
    loaded: dict[int, BackboneRecord] = {}
    for (shard, row_group), group in groups.items():
        path = shard_root / shard
        if not path.is_file():
            raise ValueError(f"Indexed backbone shard is missing: {path}")
        cached = parquet_cache.pop(shard, None)
        if cached is None:
            shard_info = index.execute(
                "SELECT size, mtime_ns FROM shards WHERE name=?", (shard,)
            ).fetchone()
            if shard_info is None:
                raise ValueError(f"Shard is missing from the index: {shard}")
            expected_size, expected_mtime = map(int, shard_info)
            parquet = pq.ParquetFile(path)
        else:
            expected_size, expected_mtime, parquet = cached
        stat = path.stat()
        if stat.st_size != expected_size or (
            verify_mtime and stat.st_mtime_ns != expected_mtime
        ):
            parquet.close()
            raise ValueError(f"Indexed backbone shard changed since validation: {path}")
        parquet_cache[shard] = (expected_size, expected_mtime, parquet)
        if len(parquet_cache) > PARQUET_CACHE_SIZE:
            _, (_, _, evicted) = parquet_cache.popitem(last=False)
            evicted.close()
        columns = list(BACKBONE_COLUMNS)
        table = parquet.read_row_group(row_group, columns=columns)
        if table.column_names != columns:
            raise ValueError(f"Incompatible backbone shard schema: {path}")
        for reference in group:
            row_index = reference.row_in_group
            if row_index >= table.num_rows:
                raise ValueError(f"{reference.id}: invalid indexed row offset.")
            row = table.slice(row_index, 1).to_pylist()[0]
            sequence = row["sequence"]
            residue_ids = row["residue_ids"]
            coordinates_blob = row.get("coordinates")
            if (
                row["id"] != reference.id
                or not isinstance(sequence, str)
                or not sequence
                or set(sequence) - VALID_RESIDUES
                or len(sequence) != reference.length
                or not isinstance(residue_ids, list)
                or len(residue_ids) != reference.length
                or any(not isinstance(value, str) or not value for value in residue_ids)
                or len(set(residue_ids)) != reference.length
            ):
                raise ValueError(
                    f"{reference.id}: backbone data differs from its validated index."
                )
            expected_bytes = reference.length * 3 * 3 * np.dtype("<f4").itemsize
            if (
                not isinstance(coordinates_blob, bytes)
                or len(coordinates_blob) != expected_bytes
            ):
                raise ValueError(
                    f"{reference.id}: expected float32 N/CA/C coordinates."
                )
            coordinates = (
                np.frombuffer(coordinates_blob, dtype="<f4")
                .reshape(reference.length, 3, 3)
                .copy()
            )
            loaded[reference.rowid] = BackboneRecord(
                id=reference.id,
                sequence=sequence,
                residue_ids=residue_ids,
                coordinates=coordinates,
                split=split,
            )
    return [loaded[reference.rowid] for reference in references]


def load_backbone_pool(path: str | Path) -> BackbonePool:
    """Open a validated standalone package or preparation work directory."""
    candidate = Path(path).expanduser()
    if candidate.name in {"backbones.sqlite", "dataset.json"}:
        candidate = candidate.parent
    if candidate.name == "backbone_index":
        candidate = candidate.parent
    root = candidate.resolve(strict=True)
    manifest_path = root / "dataset.json"
    packaged = manifest_path.is_file()
    if packaged:
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("format") != "indexed_atlas_backbones"
            or manifest.get("version") != 1
            or manifest.get("index_schema") != INDEX_SCHEMA
            or manifest.get("coordinates")
            != {
                "atoms": ["N", "CA", "C"],
                "dtype": "little-endian float32",
                "shape": "[length, 3, 3]",
            }
        ):
            raise ValueError("Unsupported packaged backbone dataset format.")

        def package_path(key: str) -> Path:
            relative = Path(manifest[key])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Package {key} must be a relative path.")
            return root / relative

        stages = json.loads(package_path("stage_audit").read_text())
        marker = stages["backbone_index"]["complete.json"]
        split_marker = stages["backbone_split"]["complete.json"]
        index_stage = stages["backbone_index"]["stage.json"]
        split_stage = stages["backbone_split"]["stage.json"]
        if (
            manifest.get("splits") != marker.get("splits")
            or manifest.get("proteins") != marker.get("proteins")
            or manifest.get("shard_count") != marker.get("shards")
        ):
            raise ValueError("Package counts differ from the completion audit.")
        index_path = package_path("index")
        split_path = package_path("split_audit")
        shard_root = package_path("shards")
    else:
        manifest_path = root / "backbone_index" / "complete.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Validated backbone completion marker is missing: {manifest_path}"
            )
        marker = json.loads(manifest_path.read_text())
        split_marker_path = root / "backbone_split" / "complete.json"
        if not split_marker_path.is_file():
            raise FileNotFoundError(
                f"Validated split completion marker is missing: {split_marker_path}"
            )
        split_marker = json.loads(split_marker_path.read_text())
        index_stage = json.loads((root / "backbone_index" / "stage.json").read_text())
        split_stage = json.loads((root / "backbone_split" / "stage.json").read_text())
        index_path = root / "backbone_index" / "backbones.sqlite"
        split_path = root / "backbone_split" / "splits.sqlite"
        shard_root = root / "backbones" / "shards"
    if (
        marker.get("index_schema") != INDEX_SCHEMA
        or marker.get("backbone_stage_id")
        != index_stage.get("settings", {}).get("backbones")
        or marker.get("split_stage_id") != split_stage.get("id")
        or split_marker.get("backbone_stage_id") != marker.get("backbone_stage_id")
        or index_stage.get("settings", {}).get("split") != split_stage.get("id")
        or split_stage.get("settings", {}).get("backbones")
        != marker.get("backbone_stage_id")
        or marker.get("splits") != {key: split_marker.get(key) for key in SPLITS}
    ):
        raise ValueError(
            "Backbone completion markers do not identify one validated split."
        )
    split_counts = marker["splits"]
    if (
        set(split_counts) != set(SPLITS)
        or any(
            type(split_counts[key]) is not int or split_counts[key] < 0
            for key in SPLITS
        )
        or sum(split_counts.values()) != marker.get("proteins")
    ):
        raise ValueError("Invalid split counts in backbone completion marker.")

    if not index_path.is_file() or not split_path.is_file():
        raise FileNotFoundError("Validated backbone or split SQLite index is missing.")
    index = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
    parquet_cache: OrderedDict[str, tuple[int, int, pq.ParquetFile]] = OrderedDict()
    try:
        index.execute(
            "ATTACH DATABASE ? AS split",
            (f"file:{split_path}?mode=ro",),
        )
        indexed_counts = {split: 0 for split in SPLITS}
        indexed_counts.update(
            index.execute("SELECT split, COUNT(*) FROM proteins GROUP BY split")
        )
        assigned_counts = {split: 0 for split in SPLITS}
        assigned_counts.update(
            index.execute(
                "SELECT split, COUNT(*) FROM split.assignments GROUP BY split"
            )
        )
        if indexed_counts != split_counts or assigned_counts != split_counts:
            raise ValueError(
                "Backbone index counts differ from the completion markers."
            )
        if index.execute("SELECT COUNT(*) FROM shards").fetchone()[0] != marker.get(
            "shards"
        ):
            raise ValueError("Backbone shard count differs from the completion marker.")
        unprocessed = index.execute(
            "SELECT COUNT(*) FROM split.source_shards WHERE processed<>1"
        ).fetchone()[0]
        if unprocessed:
            raise ValueError("Backbone index and split assignments are inconsistent.")

        validation_rows = index.execute(
            """
            SELECT sequence, representative_id
            FROM split.validation ORDER BY representative_id
            """
        ).fetchall()
        validation = []
        for sequence, representative_id in validation_rows:
            if (
                not isinstance(sequence, str)
                or not sequence
                or set(sequence) - VALID_RESIDUES
            ):
                raise ValueError(
                    "Fixed validation sequence differs from its split index."
                )
            reference = index.execute(
                """
                SELECT id, length FROM proteins
                WHERE id=? AND split='validation'
                AND EXISTS (
                    SELECT 1 FROM split.assignments s
                    WHERE s.id=proteins.id AND s.split='validation'
                )
                """,
                (representative_id,),
            ).fetchone()
            if (
                reference is None
                or reference[0] != representative_id
                or int(reference[1]) != len(sequence)
            ):
                raise ValueError(
                    "Fixed validation record differs from the backbone index."
                )
            validation.append(
                BackboneRecord(
                    id=representative_id,
                    sequence=sequence,
                    residue_ids=None,
                    coordinates=np.empty((0, 3, 3), dtype=np.float32),
                    split="validation",
                )
            )
        if len({record.sequence for record in validation}) != len(validation):
            raise ValueError("Fixed validation split contains duplicate sequences.")
        if len(validation) != split_counts["validation"]:
            raise ValueError("Fixed validation set differs from its completion marker.")

        count = split_counts["train"]
        rowids = np.fromiter(
            (
                int(row[0])
                for row in index.execute(
                    "SELECT rowid FROM proteins WHERE split='train' ORDER BY rowid"
                )
            ),
            dtype=np.int64,
            count=count,
        )
        if len(rowids) != count or len(validation) != split_counts["validation"]:
            raise ValueError(
                "Failed to load all eligible training/fixed validation records."
            )
        max_length = int(
            index.execute(
                "SELECT MAX(length) FROM proteins WHERE split IN ('train','validation')"
            ).fetchone()[0]
        )
        return BackbonePool(
            root,
            index,
            rowids,
            validation,
            max_length=max_length,
            train_count=count,
            split_counts=split_counts,
            parquet_cache=parquet_cache,
            shard_root=shard_root,
            manifest_path=manifest_path,
            verify_mtime=not packaged,
        )
    except Exception:
        for _, _, parquet in parquet_cache.values():
            parquet.close()
        index.close()
        raise
