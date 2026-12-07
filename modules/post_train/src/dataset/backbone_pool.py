"""Validated, on-demand access to the indexed N/CA/C backbone pool."""

from __future__ import annotations

import json
import sqlite3
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

INDEX_SCHEMA = 2
ABLATION_METADATA_SCHEMA = 1
BACKBONE_COLUMNS = ("id", "sequence", "residue_ids", "coordinates")
QUALITY_METADATA_COLUMNS = (
    "id",
    "split",
    "length",
    "ptm",
    "mean_plddt",
    "uniprot_accession",
)
TRAINING_CLUSTER_COLUMNS = ("id", "cluster_id")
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
class TrainingClusters:
    cluster_ids: tuple[str, ...]
    record_cluster_codes: NDArray[np.int32]
    offsets: NDArray[np.int64]
    members: NDArray[np.int32]

    @property
    def cluster_count(self) -> int:
        return len(self.cluster_ids)

    def cluster_ids_for_indices(
        self, indices: NDArray[np.int64] | list[int]
    ) -> list[str]:
        return [
            self.cluster_ids[int(self.record_cluster_codes[int(index)])]
            for index in indices
        ]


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
        clusters: TrainingClusters | None = None,
        ablation_metadata: dict[str, Any] | None = None,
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
        self.clusters = clusters
        self.ablation_metadata = ablation_metadata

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


def _resolve_relative_path(root: Path, relative: Any, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"Package {label} must be a relative path.")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Package {label} must be a relative path.")
    return root / path


def _load_ablation_metadata(
    root: Path,
    index: sqlite3.Connection,
    *,
    packaged: bool,
    manifest: dict[str, Any] | None,
    marker: dict[str, Any],
    index_stage: dict[str, Any],
    split_counts: dict[str, int],
    require_clusters: bool,
    min_ptm: float | None = None,
    min_mean_plddt: float | None = None,
) -> tuple[TrainingClusters | None, dict[str, Any] | None, np.ndarray | None]:
    has_filters = min_ptm is not None or min_mean_plddt is not None
    require_metadata = require_clusters or has_filters
    if packaged:
        assert manifest is not None
        meta_entry = manifest.get("ablation_metadata")
        if meta_entry is None:
            if require_metadata:
                raise FileNotFoundError(
                    "Packaged backbone pool is missing ablation_metadata required "
                    "for cluster-balanced sampling or quality filtering."
                )
            return None, None, None
        if not isinstance(meta_entry, dict):
            raise ValueError("Package ablation_metadata must be a JSON object.")
        if meta_entry.get("schema_version") != ABLATION_METADATA_SCHEMA:
            raise ValueError("Unsupported ablation_metadata schema_version.")
        completion_path = _resolve_relative_path(
            root, meta_entry.get("completion"), "ablation_metadata.completion"
        )
        audit_path = _resolve_relative_path(
            root, meta_entry.get("audit"), "ablation_metadata.audit"
        )
        quality_path = _resolve_relative_path(
            root,
            meta_entry.get("quality_metadata"),
            "ablation_metadata.quality_metadata",
        )
        clusters_path = _resolve_relative_path(
            root,
            meta_entry.get("training_clusters"),
            "ablation_metadata.training_clusters",
        )
        expected_stage_id = meta_entry.get("stage_id")
    else:
        meta_root = root / "ablation_metadata"
        completion_path = meta_root / "complete.json"
        if not completion_path.is_file():
            if require_metadata:
                raise FileNotFoundError(
                    f"Ablation metadata completion marker is missing: {completion_path}"
                )
            return None, None, None
        audit_path = meta_root / "audit.json"
        stage_path = meta_root / "stage.json"
        quality_path = meta_root / "quality_metadata.parquet"
        clusters_path = meta_root / "training_clusters.parquet"
        if not stage_path.is_file():
            raise FileNotFoundError(
                f"Ablation metadata stage file is missing: {stage_path}"
            )
        expected_stage_id = json.loads(stage_path.read_text()).get("id")

    for required_path, label in (
        (completion_path, "ablation metadata completion"),
        (audit_path, "ablation metadata audit"),
        (quality_path, "quality metadata Parquet"),
        (clusters_path, "training clusters Parquet"),
    ):
        if not required_path.is_file():
            raise FileNotFoundError(f"Missing {label} file: {required_path}")

    completion = json.loads(completion_path.read_text())
    audit = json.loads(audit_path.read_text())
    stage_ids = completion.get("stage_ids")
    expected_clusters = completion.get("training_clusters")
    if (
        completion.get("schema_version") != ABLATION_METADATA_SCHEMA
        or audit.get("schema_version") != ABLATION_METADATA_SCHEMA
        or not isinstance(expected_stage_id, str)
        or not expected_stage_id
        or completion.get("stage_id") != expected_stage_id
        or not isinstance(stage_ids, dict)
        or stage_ids.get("backbones") != marker.get("backbone_stage_id")
        or stage_ids.get("split") != marker.get("split_stage_id")
        or stage_ids.get("index") != index_stage.get("id")
        or completion.get("records") != marker.get("proteins")
        or completion.get("training_records") != split_counts["train"]
        or type(expected_clusters) is not int
        or expected_clusters < 1
    ):
        raise ValueError(
            "Ablation metadata completion markers do not match the validated backbone pool."
        )
    audit_counts = audit.get("counts")
    if (
        not isinstance(audit_counts, dict)
        or audit_counts.get("indexed_records") != marker.get("proteins")
        or audit_counts.get("training_records") != split_counts["train"]
        or audit_counts.get("training_clusters") != expected_clusters
    ):
        raise ValueError(
            "Ablation metadata audit counts do not match the validated backbone pool."
        )

    total_records = int(marker["proteins"])
    train_count = int(split_counts["train"])
    all_ids_list: list[str] = []
    all_splits_list: list[str] = []
    all_lengths = np.empty(total_records, dtype=np.int32)
    all_to_train = np.full(total_records, -1, dtype=np.int32)
    train_ids_list: list[str] = []
    train_lengths = np.empty(train_count, dtype=np.int32)
    train_cursor = 0
    for offset, (record_id, split_name, length) in enumerate(
        index.execute("SELECT id, split, length FROM proteins ORDER BY rowid")
    ):
        all_ids_list.append(record_id)
        all_splits_list.append(split_name)
        all_lengths[offset] = int(length)
        if split_name == "train":
            if train_cursor < train_count:
                all_to_train[offset] = train_cursor
                train_lengths[train_cursor] = int(length)
            train_ids_list.append(record_id)
            train_cursor += 1
    if len(all_ids_list) != total_records or len(train_ids_list) != train_count:
        raise ValueError("Backbone index records differ from completion counts.")

    all_ids = pa.array(all_ids_list, type=pa.string())
    del all_ids_list
    quality = pq.read_table(quality_path)
    if set(QUALITY_METADATA_COLUMNS) - set(quality.column_names):
        raise ValueError(
            f"quality_metadata.parquet is missing required columns: {quality_path}"
        )
    if quality.num_rows != total_records:
        raise ValueError(
            "quality_metadata.parquet row count differs from the validated index."
        )
    quality_id_col = quality.column("id").cast(pa.string())
    if quality_id_col.null_count:
        raise ValueError("quality_metadata.parquet contains null record IDs.")
    quality_positions_arrow = pc.index_in(quality_id_col, value_set=all_ids)
    if quality_positions_arrow.null_count:
        raise ValueError(
            "quality_metadata.parquet contains record IDs absent from the validated index."
        )
    quality_positions = quality_positions_arrow.to_numpy(zero_copy_only=False)
    if not np.all(np.bincount(quality_positions, minlength=total_records) == 1):
        raise ValueError(
            "quality_metadata.parquet must contain each indexed record ID exactly once."
        )

    quality_splits = quality.column("split").cast(pa.string())
    if quality_splits.null_count:
        raise ValueError("quality_metadata.parquet contains null splits.")
    expected_splits = pc.take(
        pa.array(all_splits_list, type=pa.string()), quality_positions_arrow
    )
    if not pc.all(pc.equal(quality_splits, expected_splits)).as_py():
        raise ValueError(
            "quality_metadata.parquet split assignments differ from the validated index."
        )
    del all_splits_list, expected_splits

    quality_lengths_col = quality.column("length")
    if quality_lengths_col.null_count:
        raise ValueError("quality_metadata.parquet contains null lengths.")
    quality_lengths = quality_lengths_col.to_numpy(zero_copy_only=False)
    if not np.array_equal(quality_lengths, all_lengths[quality_positions]):
        raise ValueError(
            "quality_metadata.parquet lengths differ from the validated index."
        )
    del all_lengths, quality_lengths, quality_positions_arrow

    quality_train_positions = all_to_train[quality_positions]
    quality_is_train = quality_train_positions >= 0
    eligible_train_positions = quality_train_positions[quality_is_train]
    del all_to_train, quality_positions, quality_train_positions

    train_scores: dict[str, np.ndarray] = {}
    for score_name in ("ptm", "mean_plddt"):
        score_col = quality.column(score_name)
        if score_col.null_count:
            raise ValueError(
                f"quality_metadata.parquet contains null {score_name} values."
            )
        values = score_col.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        if not np.all(np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0)):
            raise ValueError(
                f"quality_metadata.parquet {score_name} values must be finite and in [0, 1]."
            )
        if has_filters:
            aligned = np.empty(train_count, dtype=np.float64)
            aligned[eligible_train_positions] = values[quality_is_train]
            train_scores[score_name] = aligned
    del quality, all_ids, quality_is_train, eligible_train_positions

    eligible_mask: np.ndarray | None = None
    if has_filters:
        eligible_mask = np.ones(train_count, dtype=bool)
        if min_ptm is not None:
            eligible_mask &= train_scores["ptm"] >= min_ptm
        if min_mean_plddt is not None:
            eligible_mask &= train_scores["mean_plddt"] >= min_mean_plddt
        eligible_count = int(eligible_mask.sum())
        if eligible_count == 0:
            raise ValueError(
                "Quality filters leave zero eligible training records."
            )
    else:
        eligible_count = train_count
    del train_scores

    train_ids = pa.array(train_ids_list, type=pa.string())
    del train_ids_list
    cluster_table = pq.read_table(clusters_path)
    if set(TRAINING_CLUSTER_COLUMNS) - set(cluster_table.column_names):
        raise ValueError(
            f"training_clusters.parquet is missing required columns: {clusters_path}"
        )
    if cluster_table.num_rows != train_count:
        raise ValueError(
            "training_clusters.parquet row count differs from the training split."
        )
    cluster_record_ids = cluster_table.column("id").cast(pa.string())
    cluster_labels = cluster_table.column("cluster_id").cast(pa.string())
    if cluster_record_ids.null_count or cluster_labels.null_count:
        raise ValueError("training_clusters.parquet contains null IDs or cluster IDs.")
    if pc.any(pc.equal(pc.utf8_length(cluster_labels), 0)).as_py():
        raise ValueError("training_clusters.parquet contains empty cluster IDs.")

    train_positions_arrow = pc.index_in(cluster_record_ids, value_set=train_ids)
    if train_positions_arrow.null_count:
        raise ValueError(
            "training_clusters.parquet contains IDs outside the eligible training split."
        )
    train_positions = train_positions_arrow.to_numpy(zero_copy_only=False)
    if not np.all(np.bincount(train_positions, minlength=train_count) == 1):
        raise ValueError(
            "training_clusters.parquet must contain each training record ID exactly once."
        )
    del train_ids, train_positions_arrow, cluster_record_ids

    encoded = pc.dictionary_encode(cluster_labels).combine_chunks()
    unique_clusters = encoded.dictionary
    num_clusters = len(unique_clusters)
    if num_clusters != expected_clusters:
        raise ValueError(
            "training_clusters.parquet unique cluster count differs from completion metadata."
        )
    sort_order = pc.sort_indices(unique_clusters)
    sorted_cluster_ids = tuple(pc.take(unique_clusters, sort_order).to_pylist())
    inverse_order = np.empty(num_clusters, dtype=np.int32)
    inverse_order[sort_order.to_numpy(zero_copy_only=False)] = np.arange(
        num_clusters, dtype=np.int32
    )
    raw_codes = encoded.indices.to_numpy(zero_copy_only=False)
    record_cluster_codes = np.empty(train_count, dtype=np.int32)
    record_cluster_codes[train_positions] = inverse_order[raw_codes]
    del cluster_table, cluster_labels, encoded, unique_clusters, sort_order, raw_codes, train_positions

    if eligible_mask is not None:
        # Recompute cluster membership and sizes over the surviving eligible records.
        filtered_codes = record_cluster_codes[eligible_mask]
        surviving = np.flatnonzero(
            np.bincount(filtered_codes, minlength=num_clusters) > 0
        )
        effective_cluster_ids = tuple(
            sorted_cluster_ids[int(index)] for index in surviving
        )
        remap = np.full(num_clusters, -1, dtype=np.int32)
        remap[surviving] = np.arange(len(surviving), dtype=np.int32)
        record_cluster_codes = remap[filtered_codes]
        effective_num_clusters = len(effective_cluster_ids)
        effective_lengths = train_lengths[eligible_mask]
    else:
        effective_cluster_ids = sorted_cluster_ids
        effective_num_clusters = num_clusters
        effective_lengths = train_lengths

    # Stable argsort keeps members within each cluster in canonical train_rowids order.
    members = np.argsort(record_cluster_codes, kind="stable").astype(
        np.int32, copy=False
    )
    counts = np.bincount(record_cluster_codes, minlength=effective_num_clusters)
    offsets = np.empty(effective_num_clusters + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])

    clusters = TrainingClusters(
        cluster_ids=effective_cluster_ids,
        record_cluster_codes=record_cluster_codes,
        offsets=offsets,
        members=members,
    )
    cluster_settings = audit.get("cluster_settings")
    provenance = {
        "stage_id": expected_stage_id,
        "schema_version": ABLATION_METADATA_SCHEMA,
        "records": total_records,
        "training_records": train_count,
        "training_clusters": num_clusters,
        "eligible_training_records": eligible_count,
        "eligible_training_clusters": effective_num_clusters,
        "quality_metadata": str(quality_path),
        "training_clusters_file": str(clusters_path),
        "audit": str(audit_path),
        "quality_filter": {
            "min_ptm": min_ptm,
            "min_mean_plddt": min_mean_plddt,
            "retained_record_fraction": eligible_count / train_count,
            "retained_cluster_fraction": effective_num_clusters / num_clusters,
            "mean_length": float(effective_lengths.mean()),
            "mean_cluster_size": float(eligible_count / effective_num_clusters),
            "singleton_clusters": int(np.sum(counts == 1)),
            "max_cluster_size": int(counts.max()),
        },
        "cluster_settings": (
            {
                key: cluster_settings[key]
                for key in (
                    "identity",
                    "coverage",
                    "coverage_mode",
                    "cluster_mode",
                    "sequence_identity_mode",
                    "sensitivity",
                )
                if key in cluster_settings
            }
            if isinstance(cluster_settings, dict)
            else None
        ),
    }
    return clusters, provenance, eligible_mask


def load_backbone_pool(
    path: str | Path,
    *,
    require_clusters: bool = False,
    min_ptm: float | None = None,
    min_mean_plddt: float | None = None,
) -> BackbonePool:
    """Open a validated standalone package or preparation work directory."""
    candidate = Path(path).expanduser()
    if candidate.name in {"backbones.sqlite", "dataset.json"}:
        candidate = candidate.parent
    if candidate.name == "backbone_index":
        candidate = candidate.parent
    root = candidate.resolve(strict=True)
    manifest_path = root / "dataset.json"
    packaged = manifest_path.is_file()
    manifest: dict[str, Any] | None = None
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
            return _resolve_relative_path(root, manifest.get(key), key)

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
        clusters, ablation_metadata, eligible_mask = _load_ablation_metadata(
            root,
            index,
            packaged=packaged,
            manifest=manifest,
            marker=marker,
            index_stage=index_stage,
            split_counts=split_counts,
            require_clusters=require_clusters,
            min_ptm=min_ptm,
            min_mean_plddt=min_mean_plddt,
        )
        if eligible_mask is not None:
            rowids = rowids[eligible_mask]
            count = int(len(rowids))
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
            clusters=clusters,
            ablation_metadata=ablation_metadata,
        )
    except Exception:
        for _, _, parquet in parquet_cache.values():
            parquet.close()
        index.close()
        raise
