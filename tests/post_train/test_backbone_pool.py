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
from modules.post_train.src.trainers.latent_alignment import sample_training_indices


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
