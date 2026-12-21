import json
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from pydantic import ValidationError

from modules.core.utils.config_loader import load_and_parse
from modules.post_train.src.config import DatasetConfig, MLMConfig, PostTrainingConfig
from modules.post_train.src.dataset.collator import collate_records
from modules.post_train.src.dataset.manifest import load_dataset, load_embeddings, load_manifest
from modules.post_train.src.dataset.sharded import ShardedDataset, load_data_source


@pytest.mark.parametrize("changes", [
    {"batch_size": 65}, {"microbatch_size": 3},
])
def test_invalid_training_config(changes):
    with pytest.raises(ValidationError):
        PostTrainingConfig(
            student={"checkpoint": "/unused/student"},
            dataset={"path": "/unused/data"},
            output_dir="/unused/output", training=changes,
        )


def test_invalid_mlm_replacement_probabilities():
    with pytest.raises(ValidationError):
        PostTrainingConfig.model_validate({
            "student": {"checkpoint": "/unused/student"},
            "dataset": {"path": "/unused/data"},
            "output_dir": "/unused/output",
            "mlm": {"mask_replace_probability": 0.8, "random_replace_probability": 0.3},
        })


def test_rejects_manifest_outside_dataset():
    with pytest.raises(ValidationError):
        DatasetConfig(path="org/data", manifest_file="../data.json")


@pytest.mark.parametrize("bad_steps", [[0], [-1], [5, 5], [10, 5]])
def test_invalid_checkpoint_steps(bad_steps):
    with pytest.raises(ValidationError):
        PostTrainingConfig(
            student={"checkpoint": "/unused/student"},
            dataset={"path": "/unused/data"},
            output_dir="/unused/output",
            training={"checkpoint_steps": bad_steps},
        )


def test_default_recipe_matches_ablation_winners():
    recipe = load_and_parse(
        "modules/post_train/configs/config.yaml", PostTrainingConfig,
    )
    assert recipe.training.batch_size == 1024
    assert recipe.alignment.pool_proteins == 512
    assert recipe.alignment.loss == "infonce"
    assert recipe.alignment.loss_weight == 0.5
    assert recipe.alignment.projection_dim == 512
    assert recipe.alignment.initial_temperature == 0.07
    assert recipe.mlm.loss_weight == 1.0
    assert recipe.mlm.mask_probability == 0.10
    assert recipe.training.encoder_lr == 5e-5
    assert recipe.training.epochs == 1
    assert recipe.training.max_steps is None
    assert recipe.training.checkpoint_steps == []
    assert recipe.lora.enabled is False


def test_yaml_accepts_nondefault_pool_and_recipe():
    config = load_and_parse(
        "modules/post_train/configs/config.yaml", PostTrainingConfig,
        overrides=[
            "alignment.pool_proteins=12", "alignment.projection_dim=24",
            "alignment.loss_weight=0.2", "alignment.initial_temperature=0.2",
            "mlm.loss_weight=0.25",
            "training.batch_size=24", "training.microbatch_size=3", "training.device=cpu",
            "training.betas=[0.8,0.9]", "training.gradient_clip=0.3",
            "seed=123",
        ],
    )
    assert config.alignment.pool_proteins == 12
    assert config.training.betas == (0.8, 0.9)
    assert config.training.device == "cpu"
    assert config.seed == 123
    assert config.mlm.loss_weight == 0.25


def test_residue_mapping_and_corruption(prepared_factory, vocabulary):
    manifest, _, arrays = prepared_factory(dimension=1024)
    prepared = load_manifest(manifest)
    batch = collate_records(prepared.train + prepared.validation, torch.Generator().manual_seed(7), "cpu", vocabulary=vocabulary)
    assert batch["residue_mask"].sum() == 195
    assert batch["attention_mask"].sum() == 201
    torch.testing.assert_close(batch["embeddings"], torch.from_numpy(np.concatenate(arrays)))
    assert (batch["mlm_labels"][~batch["residue_mask"]] == -100).all()
    chosen = batch["mlm_labels"] != -100
    assert chosen.any()
    assert torch.equal(batch["mlm_labels"][chosen], batch["clean_input_ids"][chosen])
    assert (batch["clean_input_ids"][:, 0] == 3).all()
    assert not batch["attention_mask"][0, -1]


def test_random_pad_remains_attended(prepared_factory, vocabulary):
    manifest, _, _ = prepared_factory()
    prepared = load_manifest(manifest)
    found = False
    for seed in range(100):
        batch = collate_records(prepared.train, torch.Generator().manual_seed(seed), "cpu", vocabulary=vocabulary)
        random_pad = (batch["input_ids"] == 0) & batch["residue_mask"]
        if random_pad.any():
            assert batch["attention_mask"][random_pad].all()
            assert (batch["mlm_labels"][random_pad] != -100).all()
            found = True
            break
    assert found


def test_configured_corruption_can_mask_all_residues(prepared_factory, vocabulary):
    manifest, _, _ = prepared_factory()
    prepared = load_manifest(manifest)
    batch = collate_records(
        prepared.train, torch.Generator().manual_seed(7), "cpu",
        vocabulary=vocabulary,
        mlm=MLMConfig(
            mask_probability=1.0, mask_replace_probability=1.0,
            random_replace_probability=0.0,
        ),
    )
    residues = batch["residue_mask"]
    assert torch.equal(batch["mlm_labels"] != -100, residues)
    assert (batch["input_ids"][residues] == 2).all()


@pytest.mark.parametrize("mutation,match", [
    (lambda p: p["metadata"].update(embedding_format="other"), "embedding_format"),
    (lambda p: p["metadata"]["embedding_schema"].update(feature_columns=["x", "x"]), "feature columns"),
    (lambda p: p["metadata"]["structural_teacher"].update(dimension=512), "dimension"),
    (lambda p: p["records"][1].update(id=p["records"][0]["id"]), "Duplicate"),
    (lambda p: p["records"][1].update(sequence=p["records"][0]["sequence"],
                                     residue_ids=p["records"][0]["residue_ids"]), "disjoint"),
    (lambda p: p["records"][0].update(embedding_file="../outside.parquet"), "within"),
    (lambda p: p["records"][0].update(residue_ids=["1:"] * 64), "identities"),
])
def test_reject_manifest_mismatch(prepared_factory, mutation, match):
    manifest, payload, _ = prepared_factory()
    mutation(payload)
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=match):
        load_manifest(manifest)


def test_data_drives_dimension_and_lengths_with_optional_teacher_provenance(
    prepared_factory, vocabulary,
):
    manifest, payload, arrays = prepared_factory(
        dimension=11, lengths=(3, 386, 5), teacher=None,
        columns=[f"latent_{index}" for index in range(11)],
    )
    prepared = load_manifest(manifest)
    assert prepared.metadata == payload["metadata"]
    batch = collate_records(
        prepared.train + prepared.validation, torch.Generator().manual_seed(7),
        "cpu", vocabulary=vocabulary,
    )
    torch.testing.assert_close(batch["embeddings"], torch.from_numpy(np.concatenate(arrays)))
    assert batch["residue_mask"].sum() == 394
    assert batch["clean_input_ids"].shape == (3, 388)


def test_parquet_dimension_must_match_declared_feature_columns(prepared_factory):
    manifest, _, _ = prepared_factory(dimension=7, teacher=None)
    row = load_manifest(manifest).train[0]
    table = pq.read_table(row.embedding_file)
    metadata = {**table.schema.metadata, b"embedding_dimension": b"6"}
    pq.write_table(table.replace_schema_metadata(metadata), row.embedding_file)
    with pytest.raises(ValueError, match="embedding metadata"):
        load_embeddings(row)


@pytest.mark.parametrize("column", ["residue_id", "amino_acid", "record_id"])
def test_parquet_checks_residue_mapping(prepared_factory, column):
    manifest, _, _ = prepared_factory()
    row = load_manifest(manifest).train[0]
    table = pq.read_table(row.embedding_file)
    original = table[column]
    values = original.to_pylist()
    if column in {"residue_index", "residue_id"}:
        values[0], values[1] = values[1], values[0]
    else:
        values[0] = "wrong"
    table = table.set_column(table.column_names.index(column), column, pa.array(values, type=original.type))
    pq.write_table(table, row.embedding_file)
    with pytest.raises(ValueError, match=column):
        load_embeddings(row)


def test_batches_read_only_feature_columns(prepared_factory, vocabulary):
    manifest, _, _ = prepared_factory()
    row = load_manifest(manifest).train[0]
    table = pq.read_table(row.embedding_file)
    index = table.column_names.index("record_id")
    wrong = pa.array(["wrong"] * table.num_rows, type=table["record_id"].type)
    pq.write_table(table.set_column(index, "record_id", wrong), row.embedding_file)
    with pytest.raises(ValueError, match="record_id"):
        load_embeddings(row)
    collate_records([row], torch.Generator().manual_seed(7), "cpu", vocabulary=vocabulary)
    pq.write_table(table.slice(0, table.num_rows - 1), row.embedding_file)
    with pytest.raises(ValueError, match="changed since the startup check"):
        collate_records([row], torch.Generator().manual_seed(7), "cpu", vocabulary=vocabulary)


@pytest.mark.parametrize("kind,match", [
    ("nan", "float32"), ("float64", "types"), ("shape", "row count"),
])
def test_invalid_target_values(prepared_factory, kind, match):
    manifest, _, arrays = prepared_factory()
    row = load_manifest(manifest).train[0]
    values = arrays[0].copy()
    if kind == "nan":
        values[0, 0] = np.nan
    elif kind == "float64":
        values = values.astype(np.float64)
    table = pq.read_table(row.embedding_file)
    if kind == "shape":
        table = table.slice(0, len(values) - 1)
    else:
        names = table.column_names[:9]
        table = pa.table({
            **{name: table[name] for name in names},
            **{name: pa.array(values[:, i]) for i, name in enumerate(row.embedding_spec.feature_columns)},
        }).replace_schema_metadata(table.schema.metadata)
    pq.write_table(table, row.embedding_file)
    with pytest.raises(ValueError, match=match):
        load_embeddings(row)


def test_hub_snapshot_records_resolved_commit_and_keeps_relative_paths(
    prepared_factory, tmp_path,
):
    manifest, _, _ = prepared_factory()
    blob = tmp_path / "manifest-blob"
    manifest.rename(blob)
    manifest.symlink_to(blob)
    snapshot = tmp_path / "snapshots" / ("a" * 40)
    snapshot.parent.mkdir()
    manifest.parent.rename(snapshot)
    config = DatasetConfig(path="org/data", revision="main")
    with patch("huggingface_hub.snapshot_download", return_value=str(snapshot)) as download:
        prepared = load_dataset(config)
    assert prepared.manifest == snapshot / "dataset.json"
    assert prepared.hub_revision == "a" * 40
    assert load_embeddings(prepared.train[0]).shape == (64, 7)
    download.assert_called_once_with(repo_id="org/data", repo_type="dataset", revision="main")


def test_local_dataset_directory_does_not_contact_hub(prepared_factory):
    manifest, _, _ = prepared_factory()
    with patch("huggingface_hub.snapshot_download") as download:
        prepared = load_dataset(DatasetConfig(path=str(manifest.parent)))
    download.assert_not_called()
    assert prepared.manifest == manifest
    assert prepared.hub_revision is None
    assert load_embeddings(prepared.train[0]).shape == (64, 7)


def test_missing_local_directory_never_falls_back_to_hub(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with patch("huggingface_hub.snapshot_download") as download:
        with pytest.raises(FileNotFoundError, match="Dataset directory"):
            load_dataset(DatasetConfig(path="./missing"))
    download.assert_not_called()


def test_sharded_dataset_loads_streams_and_replays_order(sharded_factory, prepared_factory):
    root, train_arrays, val_arrays = sharded_factory(train_lengths=(6, 7, 8, 9, 10), val_lengths=(5, 6), dimension=7)
    data = load_data_source(DatasetConfig(path=str(root)))
    assert isinstance(data, ShardedDataset)
    assert data.train_count == 5
    assert data.val_count == 2
    assert data.embedding_dim == 7
    assert data.hub_revision is None
    assert data.metadata["teacher_model"] == "MiAE-L"

    # Epoch 0 streams frozen order_index order.
    epoch0 = list(data.iter_split("train", batch_size=2, shuffle_seed=None))
    assert [r.id for r in epoch0] == [f"train-{i}:A" for i in range(5)]
    for rec in epoch0:
        np.testing.assert_allclose(rec.embeddings, train_arrays[rec.id], rtol=0, atol=0)

    val_rows = list(data.iter_split("validation", batch_size=2))
    assert [r.id for r in val_rows] == ["validation-0:A", "validation-1:A"]
    for rec in val_rows:
        np.testing.assert_allclose(rec.embeddings, val_arrays[rec.id], rtol=0, atol=0)

    # Shuffled iteration is deterministic for a given seed and covers every train record once.
    shuf_a = [r.id for r in data.iter_split("train", batch_size=2, shuffle_seed=43)]
    shuf_b = [r.id for r in data.iter_split("train", batch_size=2, shuffle_seed=43)]
    assert shuf_a == shuf_b
    assert sorted(shuf_a) == sorted(train_arrays.keys())

    # Manifest-based datasets still auto-detect to PreparedDataset.
    manifest, _, _ = prepared_factory()
    legacy = load_data_source(DatasetConfig(path=str(manifest.parent)))
    assert not isinstance(legacy, ShardedDataset)


@pytest.mark.parametrize("corruption,match", [
    ("overlap", "disjoint"),
    ("order", "strictly increasing"),
    ("length", "length"),
    ("nan", "finite, nonzero"),
    ("zero", "finite, nonzero"),
])
def test_sharded_dataset_rejects_corrupted_shards(sharded_factory, corruption, match):
    root, _, _ = sharded_factory(train_lengths=(6, 7), val_lengths=(5,), dimension=7, train_shards=1)
    train_shard = root / "train" / "part-00000.parquet"
    val_shard = root / "validation" / "part-00000.parquet"
    table = pq.read_table(train_shard)

    if corruption == "overlap":
        val_table = pq.read_table(val_shard)
        val_table = val_table.set_column(
            val_table.schema.get_field_index("sequence"),
            "sequence",
            pa.array([table["sequence"][0].as_py()], type=pa.large_string()),
        )
        val_table = val_table.set_column(
            val_table.schema.get_field_index("length"),
            "length",
            pa.array([len(table["sequence"][0].as_py())], type=pa.int32()),
        )
        pq.write_table(val_table, val_shard)
    elif corruption == "order":
        table = table.set_column(
            table.schema.get_field_index("order_index"),
            "order_index",
            pa.array([5, 5], type=pa.int64()),
        )
        pq.write_table(table, train_shard)
    elif corruption == "length":
        table = table.set_column(
            table.schema.get_field_index("length"),
            "length",
            pa.array([99, 7], type=pa.int32()),
        )
        pq.write_table(table, train_shard)
    elif corruption in ("nan", "zero"):
        emb_col = table["embeddings"].to_pylist()
        if corruption == "nan":
            emb_col[0][0][0] = float("nan")
        else:
            emb_col[0][0] = [0.0] * 7
        emb_type = pa.list_(pa.list_(pa.float32(), 7))
        table = table.set_column(
            table.schema.get_field_index("embeddings"),
            "embeddings",
            pa.array(emb_col, type=emb_type),
        )
        pq.write_table(table, train_shard)

    if corruption in ("overlap", "order", "length"):
        with pytest.raises(ValueError, match=match):
            load_data_source(DatasetConfig(path=str(root)))
    else:
        data = load_data_source(DatasetConfig(path=str(root)))
        with pytest.raises(ValueError, match=match):
            list(data.iter_split("train", batch_size=2))


def test_sharded_dataset_streams_from_hub_without_snapshot_download(sharded_factory):
    from fnmatch import fnmatch
    from types import SimpleNamespace

    root, _, _ = sharded_factory(train_lengths=(6, 7), val_lengths=(5,), dimension=7, train_shards=1)
    commit = "b" * 40
    prefix = f"datasets/org/sharded-data@{commit}"
    repo_files = [
        f"{prefix}/train/part-00000.parquet",
        f"{prefix}/validation/part-00000.parquet",
        f"{prefix}/dataset.json",
    ]
    info = SimpleNamespace(sha=commit)

    class FakeHfFileSystem:
        def glob(self, pattern):
            return [p for p in repo_files if fnmatch(p, pattern)]

        def exists(self, path):
            return path in repo_files

        def open(self, path, mode="rb"):
            rel = path.split(f"@{commit}/", 1)[1]
            return open(root / rel, mode)

    fake_api = SimpleNamespace(dataset_info=lambda repo_id, revision=None: info)
    with patch("huggingface_hub.HfApi", return_value=fake_api), \
            patch("huggingface_hub.HfFileSystem", return_value=FakeHfFileSystem()), \
            patch("huggingface_hub.snapshot_download") as download:
        data = load_data_source(DatasetConfig(path="org/sharded-data", revision="main"))
        rows = list(data.iter_split("train", batch_size=2))
    download.assert_not_called()
    assert isinstance(data, ShardedDataset)
    assert data.hub_revision == commit
    assert len(rows) == 2
