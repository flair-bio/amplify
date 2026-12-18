from unittest.mock import Mock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from modules.post_train.src.config import DatasetConfig
from modules.post_train.src.dataset.backbone_pool import BackbonePool
from modules.post_train.src.dataset.collator import collate_records


@pytest.fixture
def release(tmp_path):
    shards = tmp_path / "shards"
    shards.mkdir()
    coordinates = np.arange(18, dtype="<f4").reshape(2, 3, 3)
    for split, scores in (("train", [0.7, 0.8, 0.9, 0.95]), ("validation", [0.5])):
        pq.write_table(
            pa.table(
                {
                    "id": [f"{split}-{i}" for i in range(len(scores))],
                    "sequence": ["AC"] * len(scores),
                    "length": [2] * len(scores),
                    "coordinates": [coordinates.tobytes()] * len(scores),
                    "ptm": scores,
                    "mean_plddt": [0.9, 0.75, 0.9, 0.95][: len(scores)],
                }
            ),
            shards / f"{split}-00000.parquet",
        )
    return tmp_path, coordinates


def test_stream_filter_shuffle_and_collation(release, vocabulary):
    root, coordinates = release
    before = {path: path.read_bytes() for path in root.rglob("*.parquet")}
    pool = BackbonePool(
        DatasetConfig(
            kind="backbone_pool",
            path=str(root),
            min_ptm=0.8,
            min_mean_plddt=0.8,
        )
    )
    assert pool.train_count == 2
    assert pool.train_residues == 4
    assert [row.id for row in pool.validation] == ["validation-0"]
    first = list(pool.training_records(seed=12, buffer_size=10))
    assert {row.id for row in first} == {"train-2", "train-3"}
    assert [row.id for row in first] == [
        row.id for row in pool.training_records(seed=12, buffer_size=10)
    ]
    np.testing.assert_array_equal(first[0].coordinates, coordinates)

    class Teacher:
        embedding_dim = 3

        def encode_batch(self, inputs):
            return [torch.tensor(value[:, 0, :]) for value in inputs]

    batch = collate_records(
        first,
        torch.Generator().manual_seed(3),
        "cpu",
        vocabulary=vocabulary,
        structural_encoder=Teacher(),
    )
    torch.testing.assert_close(
        batch["embeddings"], torch.tensor(np.concatenate([coordinates[:, 0, :]] * 2))
    )
    assert before == {path: path.read_bytes() for path in root.rglob("*.parquet")}
    assert not (root / "records.parquet").exists()


def test_buffered_stream_restores_without_replaying_draws(release):
    root, _ = release
    pool = BackbonePool(DatasetConfig(kind="backbone_pool", path=str(root)))
    complete = list(pool.training_stream(seed=23, buffer_size=1))
    interrupted = pool.training_stream(seed=23, buffer_size=1)
    prefix = [next(interrupted) for _ in range(2)]
    state = interrupted.state_dict()
    assert state["cursor"]["row"] == 3
    resumed = pool.training_stream(seed=23, buffer_size=1, state=state)
    assert [row.id for row in prefix] == [row.id for row in complete[:2]]
    assert [row.id for row in resumed] == [row.id for row in complete[2:]]


def test_reject_empty_selection_and_bad_coordinates(release):
    root, _ = release
    with pytest.raises(ValueError, match="No training proteins"):
        BackbonePool(DatasetConfig(kind="backbone_pool", path=str(root), min_ptm=1.0))
    path = root / "shards" / "validation-00000.parquet"
    table = pq.read_table(path)
    table = table.set_column(
        table.schema.get_field_index("coordinates"), "coordinates", pa.array([b"bad"])
    )
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="invalid backbone coordinates"):
        BackbonePool(DatasetConfig(kind="backbone_pool", path=str(root)))


def test_nonfinite_quality_scores_are_excluded_consistently(release):
    root, _ = release
    path = root / "shards" / "train-00000.parquet"
    table = pq.read_table(path)
    table = table.set_column(
        table.schema.get_field_index("ptm"),
        "ptm",
        pa.array([None, float("nan"), float("inf"), 0.9]),
    )
    pq.write_table(table, path)
    pool = BackbonePool(
        DatasetConfig(kind="backbone_pool", path=str(root), min_ptm=0.8)
    )
    records = list(pool.training_records(seed=12, buffer_size=10))
    assert pool.train_count == len(records) == 1
    assert records[0].id == "train-3"


def test_hub_stream_is_pinned_to_resolved_revision(release):
    root, _ = release
    with (
        patch("huggingface_hub.HfApi") as api,
        patch("huggingface_hub.HfFileSystem") as filesystem,
    ):
        api.return_value.dataset_info.return_value = Mock(sha="resolved-commit")
        fs = filesystem.return_value
        fs.glob.side_effect = lambda path: [
            str(root / "shards" / path.split("/")[-1].replace("*", "00000"))
        ]
        fs.open.side_effect = open
        pool = BackbonePool(
            DatasetConfig(kind="backbone_pool", path="org/dataset", revision="main")
        )
    assert pool.hub_revision == "resolved-commit"
    assert fs.glob.call_count == 2
    assert all(
        "org/dataset@resolved-commit" in call.args[0] for call in fs.glob.call_args_list
    )
