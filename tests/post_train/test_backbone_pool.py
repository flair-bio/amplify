import json
import random
import shutil
import sqlite3

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from modules.post_train.src.dataset.backbone_pool import load_backbone_pool
from modules.post_train.src.dataset.collator import collate_records
from modules.post_train.src.trainers.latent_alignment import (
    sample_cluster_balanced_indices,
    sample_training_indices,
)


def write_pool(root, *, include_excluded=True):
    index_root = root / "backbone_index"
    split_root = root / "backbone_split"
    shard_root = root / "backbones" / "shards"
    index_root.mkdir(parents=True)
    split_root.mkdir()
    shard_root.mkdir(parents=True)
    source_rows = [
        ("z-duplicate", "AC", "train"),
        ("a-duplicate", "AC", "train"),
        ("b-unique", "AD", "train"),
        ("v-fixed", "AE", "validation"),
        ("x-excluded", "AF", "excluded"),
    ]
    if not include_excluded:
        source_rows = [row for row in source_rows if row[2] != "excluded"]
    coordinates = []
    for offset, (_, sequence, _) in enumerate(source_rows):
        values = np.zeros((len(sequence), 3, 3), dtype="<f4")
        values[:, 0, 0] = offset
        values[:, 1, 0] = offset + 1
        values[:, 2, 0] = offset + 1
        values[:, 2, 1] = offset + 1
        coordinates.append(values)
    shard_path = shard_root / "fixture.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [row[0] for row in source_rows],
                "sequence": [row[1] for row in source_rows],
                "residue_ids": [
                    [f"{i + 1}:" for i in range(len(row[1]))] for row in source_rows
                ],
                "coordinates": [value.tobytes() for value in coordinates],
            }
        ),
        shard_path,
        row_group_size=1,
    )
    stat = shard_path.stat()
    index = sqlite3.connect(index_root / "backbones.sqlite")
    index.executescript(
        """
        CREATE TABLE proteins (
            id TEXT PRIMARY KEY, shard TEXT NOT NULL, row_group INTEGER NOT NULL,
            row_in_group INTEGER NOT NULL, length INTEGER NOT NULL,
            split TEXT NOT NULL CHECK(split IN ('train','validation','excluded'))
        );
        CREATE TABLE shards (
            name TEXT PRIMARY KEY, size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL, records INTEGER NOT NULL
        );
        """
    )
    index.execute(
        "INSERT INTO shards VALUES ('fixture.parquet', ?, ?, ?)",
        (stat.st_size, stat.st_mtime_ns, len(source_rows)),
    )
    for row_group, (record_id, sequence, split) in enumerate(source_rows):
        index.execute(
            "INSERT INTO proteins VALUES (?, 'fixture.parquet', ?, 0, ?, ?)",
            (
                record_id,
                row_group,
                len(sequence),
                split,
            ),
        )
    index.commit()
    index.close()

    split = sqlite3.connect(split_root / "splits.sqlite")
    split.executescript(
        """
        CREATE TABLE assignments (
            id TEXT PRIMARY KEY, split TEXT NOT NULL, validation_hit TEXT,
            identity REAL, training_coverage REAL
        );
        CREATE TABLE source_shards (
            name TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
            processed INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE validation (
            sequence TEXT NOT NULL,
            representative_id TEXT NOT NULL
        );
        """
    )
    for record_id, sequence, split_name in source_rows:
        split.execute(
            "INSERT INTO assignments (id, split) VALUES (?, ?)", (record_id, split_name)
        )
    split.execute(
        "INSERT INTO source_shards VALUES ('fixture.parquet', ?, ?, 1)",
        (stat.st_size, stat.st_mtime_ns),
    )
    split.execute(
        "INSERT INTO validation VALUES ('AE', 'v-fixed')",
    )
    split.commit()
    split.close()

    (index_root / "stage.json").write_text(
        json.dumps(
            {
                "id": "backbone-stage",
                "settings": {
                    "backbones": "backbone-stage",
                    "index_schema": 2,
                    "split": "split-stage",
                },
            }
        )
    )
    (split_root / "stage.json").write_text(
        json.dumps({"id": "split-stage", "settings": {"backbones": "backbone-stage"}})
    )
    counts = {
        split_name: sum(row[2] == split_name for row in source_rows)
        for split_name in ("train", "validation", "excluded")
    }
    (index_root / "complete.json").write_text(
        json.dumps(
            {
                "backbone_stage_id": "backbone-stage",
                "index_schema": 2,
                "proteins": len(source_rows),
                "shards": 1,
                "split_stage_id": "split-stage",
                "splits": counts,
            }
        )
    )
    (split_root / "complete.json").write_text(
        json.dumps(
            {
                "backbone_stage_id": "backbone-stage",
                "excluded": counts["excluded"],
                "input": len(source_rows),
                "shards": 1,
                "train": 3,
                "validation": 1,
            }
        )
    )
    return coordinates


def test_loader_refuses_to_open_pool_without_completion_marker(tmp_path):
    with pytest.raises(FileNotFoundError, match="completion marker"):
        load_backbone_pool(tmp_path)


def test_pool_trusts_train_keeps_fixed_validation_and_aligns_targets(
    tmp_path, vocabulary
):
    coordinates = write_pool(tmp_path)
    pool = load_backbone_pool(tmp_path / "backbone_index" / "backbones.sqlite")
    try:
        assert pool.train_count == 3
        assert [row.id for row in pool.validation] == ["v-fixed"]
        training = pool.records(pool.train_rowids)
        assert {row.id for row in training} == {
            "z-duplicate",
            "a-duplicate",
            "b-unique",
        }
        assert not {row.id for row in training} & {
            "x-excluded",
            "v-fixed",
        }
        np.testing.assert_array_equal(
            next(row.coordinates for row in training if row.id == "b-unique"),
            coordinates[2],
        )

        class FakeTeacher:
            embedding_dim = 1024

            def __init__(self):
                self.calls = 0

            def encode_batch(self, inputs):
                self.calls += 1
                return [
                    np.full((len(item), 1024), index + 1, dtype=np.float32)
                    for index, item in enumerate(inputs)
                ]

        teacher = FakeTeacher()
        batch = collate_records(
            training,
            torch.Generator().manual_seed(7),
            "cpu",
            vocabulary=vocabulary,
            structural_encoder=teacher,
        )
        assert teacher.calls == 1
        assert batch["embeddings"].shape == (6, 1024)
        assert batch["residue_mask"].sum().item() == 6
        assert batch["embeddings"][:, 0].tolist() == [1, 1, 2, 2, 3, 3]
        validation_batch = collate_records(
            pool.validation,
            torch.Generator().manual_seed(7),
            "cpu",
            vocabulary=vocabulary,
            structural_encoder=teacher,
            include_structure_targets=False,
        )
        assert teacher.calls == 1
        assert validation_batch["embeddings"].shape == (0, 0)
    finally:
        pool.close()


def test_pool_context_manager_accepts_empty_split(tmp_path):
    write_pool(tmp_path, include_excluded=False)
    with load_backbone_pool(tmp_path) as pool:
        assert pool.split_counts == {
            "train": 3,
            "validation": 1,
            "excluded": 0,
        }


def test_packaged_pool_uses_relative_paths_and_survives_copy(tmp_path):
    work = tmp_path / "work"
    write_pool(work)
    package = tmp_path / "package"
    (package / "audit").mkdir(parents=True)
    (package / "shards").mkdir()
    stages = {
        stage: {
            name: json.loads((work / stage / name).read_text())
            for name in ("complete.json", "stage.json")
        }
        for stage in ("backbone_index", "backbone_split")
    }
    (package / "audit/stages.json").write_text(json.dumps(stages))
    for source, target in (
        ("backbone_index/backbones.sqlite", "backbones.sqlite"),
        ("backbone_split/splits.sqlite", "audit/splits.sqlite"),
        ("backbones/shards/fixture.parquet", "shards/fixture.parquet"),
    ):
        shutil.copyfile(work / source, package / target)
    (package / "dataset.json").write_text(
        json.dumps(
            {
                "format": "indexed_atlas_backbones",
                "version": 1,
                "index_schema": 2,
                "index": "backbones.sqlite",
                "shards": "shards",
                "split_audit": "audit/splits.sqlite",
                "stage_audit": "audit/stages.json",
                "proteins": 5,
                "shard_count": 1,
                "splits": {"train": 3, "validation": 1, "excluded": 1},
                "coordinates": {
                    "atoms": ["N", "CA", "C"],
                    "dtype": "little-endian float32",
                    "shape": "[length, 3, 3]",
                },
            }
        )
    )
    with load_backbone_pool(package / "backbones.sqlite") as pool:
        assert pool.root == package
        assert pool.manifest_path == package / "dataset.json"
        assert {row.id for row in pool.records(pool.train_rowids)} == {
            "z-duplicate",
            "a-duplicate",
            "b-unique",
        }
        assert [row.id for row in pool.validation] == ["v-fixed"]


def test_step_limited_sampling_is_seeded_and_unique_within_each_batch():
    first = random.Random(23)
    second = random.Random(23)
    batch_a = sample_training_indices(100, 12, first)
    batch_b = sample_training_indices(100, 12, second)
    assert batch_a == batch_b
    assert len(set(batch_a)) == 12


def _write_ablation_metadata(
    work,
    *,
    quality_rows=None,
    cluster_rows=None,
    stage_id="meta-stage-1",
    expected_clusters=2,
):
    meta_root = work / "ablation_metadata"
    meta_root.mkdir(parents=True, exist_ok=True)
    if quality_rows is None:
        # Deliberately reversed relative to backbones.sqlite row order to test ID join.
        quality_rows = [
            ("x-excluded", "excluded", 2, 0.72, 0.85, "P00005"),
            ("v-fixed", "validation", 2, 0.81, 0.90, "P00004"),
            ("b-unique", "train", 2, 0.77, 0.88, "P00003"),
            ("a-duplicate", "train", 2, 0.68, 0.84, "P00002"),
            ("z-duplicate", "train", 2, 0.69, 0.83, "P00001"),
        ]
    if cluster_rows is None:
        # Exact duplicates share a cluster; shuffled order relative to backbones.sqlite.
        cluster_rows = [
            ("b-unique", "clu_b"),
            ("a-duplicate", "clu_a"),
            ("z-duplicate", "clu_a"),
        ]
    pq.write_table(
        pa.table(
            {
                "id": pa.array([row[0] for row in quality_rows], type=pa.string()),
                "split": pa.array([row[1] for row in quality_rows], type=pa.string()),
                "length": pa.array([row[2] for row in quality_rows], type=pa.int32()),
                "ptm": pa.array([row[3] for row in quality_rows], type=pa.float64()),
                "mean_plddt": pa.array(
                    [row[4] for row in quality_rows], type=pa.float64()
                ),
                "uniprot_accession": pa.array(
                    [row[5] for row in quality_rows], type=pa.string()
                ),
            }
        ),
        meta_root / "quality_metadata.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "id": pa.array([row[0] for row in cluster_rows], type=pa.string()),
                "cluster_id": pa.array(
                    [row[1] for row in cluster_rows], type=pa.string()
                ),
            }
        ),
        meta_root / "training_clusters.parquet",
    )
    stage_ids = {
        "backbones": "backbone-stage",
        "index": "backbone-stage",
        "screened": "screened-stage",
        "split": "split-stage",
    }
    (meta_root / "stage.json").write_text(json.dumps({"id": stage_id}))
    (meta_root / "complete.json").write_text(
        json.dumps(
            {
                "audit": "audit.json",
                "quality_metadata": "quality_metadata.parquet",
                "records": len(quality_rows),
                "schema_version": 1,
                "stage_id": stage_id,
                "stage_ids": stage_ids,
                "training_clusters": expected_clusters,
                "training_clusters_file": "training_clusters.parquet",
                "training_records": len(cluster_rows),
            }
        )
    )
    (meta_root / "audit.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "counts": {
                    "indexed_records": len(quality_rows),
                    "training_records": len(cluster_rows),
                    "training_clusters": expected_clusters,
                },
                "cluster_settings": {
                    "identity": 0.3,
                    "coverage": 0.8,
                    "coverage_mode": 0,
                    "cluster_mode": 0,
                },
            }
        )
    )
    return meta_root


def test_ablation_metadata_joins_by_id_and_balances_clusters(tmp_path):
    write_pool(tmp_path)
    _write_ablation_metadata(tmp_path)
    with load_backbone_pool(tmp_path, require_clusters=True) as pool:
        assert pool.clusters is not None
        assert pool.clusters.cluster_ids == ("clu_a", "clu_b")
        assert pool.ablation_metadata is not None
        assert pool.ablation_metadata["stage_id"] == "meta-stage-1"
        assert pool.ablation_metadata["training_clusters"] == 2

        # Verify record-ID join onto train_rowids order (z-duplicate, a-duplicate, b-unique).
        train_records = pool.records(pool.train_rowids)
        assert [row.id for row in train_records] == [
            "z-duplicate",
            "a-duplicate",
            "b-unique",
        ]
        assert pool.clusters.cluster_ids_for_indices([0, 1, 2]) == [
            "clu_a",
            "clu_a",
            "clu_b",
        ]

        # Batch of 2 must draw one member from each cluster, reproducibly.
        first = sample_cluster_balanced_indices(pool.clusters, 2, random.Random(17))
        second = sample_cluster_balanced_indices(pool.clusters, 2, random.Random(17))
        assert first == second
        assert len(set(pool.clusters.cluster_ids_for_indices(first))) == 2

        # Over many single-record draws, singleton clu_b (~50%) balances two-member clu_a (~50%).
        rng = random.Random(99)
        draws = [
            sample_cluster_balanced_indices(pool.clusters, 1, rng)[0]
            for _ in range(400)
        ]
        b_fraction = sum(index == 2 for index in draws) / len(draws)
        assert 0.40 <= b_fraction <= 0.60

        with pytest.raises(ValueError, match="eligible training clusters"):
            sample_cluster_balanced_indices(pool.clusters, 3, random.Random(0))


def test_ablation_metadata_rejects_missing_and_corrupted_sidecars(tmp_path):
    work = tmp_path / "missing"
    write_pool(work)
    with pytest.raises(FileNotFoundError, match="Ablation metadata"):
        load_backbone_pool(work, require_clusters=True)

    bad_split = tmp_path / "bad_split"
    write_pool(bad_split)
    _write_ablation_metadata(
        bad_split,
        quality_rows=[
            ("x-excluded", "train", 2, 0.72, 0.85, "P00005"),
            ("v-fixed", "validation", 2, 0.81, 0.90, "P00004"),
            ("b-unique", "train", 2, 0.77, 0.88, "P00003"),
            ("a-duplicate", "train", 2, 0.68, 0.84, "P00002"),
            ("z-duplicate", "train", 2, 0.69, 0.83, "P00001"),
        ],
    )
    with pytest.raises(ValueError, match="split assignments differ"):
        load_backbone_pool(bad_split, require_clusters=True)

    bad_cluster = tmp_path / "bad_cluster"
    write_pool(bad_cluster)
    _write_ablation_metadata(
        bad_cluster,
        cluster_rows=[
            ("x-excluded", "clu_b"),
            ("a-duplicate", "clu_a"),
            ("z-duplicate", "clu_a"),
        ],
    )
    with pytest.raises(ValueError, match="outside the eligible training split"):
        load_backbone_pool(bad_cluster, require_clusters=True)


def test_packaged_pool_loads_ablation_metadata_sidecars(tmp_path):
    work = tmp_path / "work"
    write_pool(work)
    _write_ablation_metadata(work)
    package = tmp_path / "package"
    (package / "audit").mkdir(parents=True)
    (package / "shards").mkdir()
    stages = {
        stage: {
            name: json.loads((work / stage / name).read_text())
            for name in ("complete.json", "stage.json")
        }
        for stage in ("backbone_index", "backbone_split")
    }
    (package / "audit/stages.json").write_text(json.dumps(stages))
    for source, target in (
        ("backbone_index/backbones.sqlite", "backbones.sqlite"),
        ("backbone_split/splits.sqlite", "audit/splits.sqlite"),
        ("backbones/shards/fixture.parquet", "shards/fixture.parquet"),
        ("ablation_metadata/quality_metadata.parquet", "quality_metadata.parquet"),
        ("ablation_metadata/training_clusters.parquet", "training_clusters.parquet"),
        ("ablation_metadata/audit.json", "audit/ablation_metadata.json"),
        ("ablation_metadata/complete.json", "audit/ablation_metadata_complete.json"),
    ):
        shutil.copyfile(work / source, package / target)
    (package / "dataset.json").write_text(
        json.dumps(
            {
                "format": "indexed_atlas_backbones",
                "version": 1,
                "index_schema": 2,
                "index": "backbones.sqlite",
                "shards": "shards",
                "split_audit": "audit/splits.sqlite",
                "stage_audit": "audit/stages.json",
                "proteins": 5,
                "shard_count": 1,
                "splits": {"train": 3, "validation": 1, "excluded": 1},
                "coordinates": {
                    "atoms": ["N", "CA", "C"],
                    "dtype": "little-endian float32",
                    "shape": "[length, 3, 3]",
                },
                "ablation_metadata": {
                    "audit": "audit/ablation_metadata.json",
                    "completion": "audit/ablation_metadata_complete.json",
                    "quality_metadata": "quality_metadata.parquet",
                    "schema_version": 1,
                    "stage_id": "meta-stage-1",
                    "training_clusters": "training_clusters.parquet",
                },
            }
        )
    )
    with load_backbone_pool(package, require_clusters=True) as pool:
        assert pool.clusters is not None
        assert pool.clusters.cluster_count == 2
        assert pool.ablation_metadata is not None
        assert pool.ablation_metadata["stage_id"] == "meta-stage-1"


def test_quality_filters_restrict_train_and_recompute_clusters(tmp_path):
    write_pool(tmp_path)
    # Scores from _write_ablation_metadata:
    # z-duplicate: ptm=0.69, plddt=0.83 (clu_a)
    # a-duplicate: ptm=0.68, plddt=0.84 (clu_a)
    # b-unique:    ptm=0.77, plddt=0.88 (clu_b)
    # v-fixed:     ptm=0.81, plddt=0.90 (validation - must remain untouched)
    # x-excluded:  ptm=0.72, plddt=0.85 (excluded - must remain excluded)
    _write_ablation_metadata(tmp_path)

    # Filter keeps z-duplicate (ptm=0.69) and b-unique (ptm=0.77), drops a-duplicate (0.68).
    with load_backbone_pool(tmp_path, require_clusters=True, min_ptm=0.69) as pool:
        assert pool.train_count == 2
        assert [row.id for row in pool.records(pool.train_rowids)] == [
            "z-duplicate",
            "b-unique",
        ]
        assert len(pool.validation) == 1
        assert pool.clusters is not None
        assert pool.clusters.cluster_ids == ("clu_a", "clu_b")
        assert pool.clusters.cluster_ids_for_indices([0, 1]) == ["clu_a", "clu_b"]
        # Both clusters now have size 1 after dropping a-duplicate.
        assert pool.clusters.offsets.tolist() == [0, 1, 2]
        assert pool.ablation_metadata is not None
        qf = pool.ablation_metadata["quality_filter"]
        assert qf["min_ptm"] == 0.69
        assert qf["min_mean_plddt"] is None
        assert qf["singleton_clusters"] == 2
        assert qf["max_cluster_size"] == 1

    # Stricter filter drops all of clu_a, leaving only b-unique in clu_b.
    with load_backbone_pool(
        tmp_path, require_clusters=True, min_ptm=0.75, min_mean_plddt=0.85
    ) as pool:
        assert pool.train_count == 1
        assert [row.id for row in pool.records(pool.train_rowids)] == ["b-unique"]
        assert len(pool.validation) == 1
        assert pool.clusters is not None
        assert pool.clusters.cluster_ids == ("clu_b",)
        assert pool.clusters.cluster_count == 1
        assert sample_cluster_balanced_indices(pool.clusters, 1, random.Random(0)) == [0]

    # Filter eliminating all training records fails clearly.
    with pytest.raises(ValueError, match="zero eligible training records"):
        load_backbone_pool(tmp_path, min_ptm=0.95)

    # Filtering without ablation_metadata fails clearly.
    missing = tmp_path / "no_meta"
    write_pool(missing)
    with pytest.raises(FileNotFoundError, match="Ablation metadata"):
        load_backbone_pool(missing, min_ptm=0.70)
