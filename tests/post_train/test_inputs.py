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
from modules.post_train.src.dataset.dataset import ShardedDataset, load_dataset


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


def test_rejects_metadata_file_outside_dataset():
    with pytest.raises(ValidationError):
        DatasetConfig(path="org/data", metadata_file="../data.json")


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


def test_residue_mapping_and_corruption(sharded_factory, vocabulary):
    root, train_arrays, val_arrays = sharded_factory(
        train_lengths=(64,), val_lengths=(65, 66), dimension=1024, train_shards=1,
    )
    data = load_dataset(DatasetConfig(path=str(root)))
    rows = list(data.iter_split("train")) + list(data.iter_split("validation"))
    arrays = [train_arrays["train-0:A"], val_arrays["validation-0:A"], val_arrays["validation-1:A"]]
    batch = collate_records(rows, torch.Generator().manual_seed(7), "cpu", vocabulary=vocabulary)
    assert batch["residue_mask"].sum() == 195
    assert batch["attention_mask"].sum() == 201
    torch.testing.assert_close(batch["embeddings"], torch.from_numpy(np.concatenate(arrays)))
    assert (batch["mlm_labels"][~batch["residue_mask"]] == -100).all()
    chosen = batch["mlm_labels"] != -100
    assert chosen.any()
    assert torch.equal(batch["mlm_labels"][chosen], batch["clean_input_ids"][chosen])
    assert (batch["clean_input_ids"][:, 0] == 3).all()
    assert not batch["attention_mask"][0, -1]


def test_random_pad_remains_attended(sharded_factory, vocabulary):
    root, _, _ = sharded_factory(train_lengths=(64,), val_lengths=(65,), dimension=7, train_shards=1)
    rows = list(load_dataset(DatasetConfig(path=str(root))).iter_split("train"))
    found = False
    for seed in range(100):
        batch = collate_records(rows, torch.Generator().manual_seed(seed), "cpu", vocabulary=vocabulary)
        random_pad = (batch["input_ids"] == 0) & batch["residue_mask"]
        if random_pad.any():
            assert batch["attention_mask"][random_pad].all()
            assert (batch["mlm_labels"][random_pad] != -100).all()
            found = True
            break
    assert found


def test_configured_corruption_can_mask_all_residues(sharded_factory, vocabulary):
    root, _, _ = sharded_factory(train_lengths=(64,), val_lengths=(65,), dimension=7, train_shards=1)
    rows = list(load_dataset(DatasetConfig(path=str(root))).iter_split("train"))
    batch = collate_records(
        rows, torch.Generator().manual_seed(7), "cpu",
        vocabulary=vocabulary,
        mlm=MLMConfig(
            mask_probability=1.0, mask_replace_probability=1.0,
            random_replace_probability=0.0,
        ),
    )
    residues = batch["residue_mask"]
    assert torch.equal(batch["mlm_labels"] != -100, residues)
    assert (batch["input_ids"][residues] == 2).all()


def test_hub_snapshot_records_resolved_commit(sharded_factory, tmp_path):
    root, _, _ = sharded_factory(train_lengths=(64,), val_lengths=(65,), dimension=7, train_shards=1)
    snapshot = tmp_path / "snapshots" / ("a" * 40)
    snapshot.parent.mkdir()
    root.rename(snapshot)
    config = DatasetConfig(path="org/data", revision="main")
    with patch("huggingface_hub.snapshot_download", return_value=str(snapshot)) as download:
        data = load_dataset(config)
    assert data.root == snapshot
    assert data.hub_revision == "a" * 40
    assert next(data.iter_split("train")).embeddings.shape == (64, 7)
    download.assert_called_once_with(repo_id="org/data", repo_type="dataset", revision="main")


def test_local_dataset_directory_does_not_contact_hub(sharded_factory):
    root, _, _ = sharded_factory(train_lengths=(64,), val_lengths=(65,), dimension=7, train_shards=1)
    with patch("huggingface_hub.snapshot_download") as download:
        data = load_dataset(DatasetConfig(path=str(root)))
    download.assert_not_called()
    assert data.root == root
    assert data.hub_revision is None
    assert next(data.iter_split("train")).embeddings.shape == (64, 7)


def test_missing_local_directory_never_falls_back_to_hub(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with patch("huggingface_hub.snapshot_download") as download:
        with pytest.raises(FileNotFoundError, match="Dataset directory"):
            load_dataset(DatasetConfig(path="./missing"))
    download.assert_not_called()


def test_sharded_dataset_loads_streams_and_replays_order(sharded_factory):
    root, train_arrays, val_arrays = sharded_factory(train_lengths=(6, 7, 8, 9, 10), val_lengths=(5, 6), dimension=7)
    data = load_dataset(DatasetConfig(path=str(root)))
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
            load_dataset(DatasetConfig(path=str(root)))
    else:
        data = load_dataset(DatasetConfig(path=str(root)))
        with pytest.raises(ValueError, match=match):
            list(data.iter_split("train", batch_size=2))
