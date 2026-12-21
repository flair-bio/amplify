import copy
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from post_train_fixtures import feature_columns, write_tokenizer

from modules.post_train.src.model.tokenization import load_vocabulary


@pytest.fixture(autouse=True, scope="module")
def bounded_cpu_threads():
    import torch

    original = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(original)


@pytest.fixture
def vocabulary(tmp_path):
    return load_vocabulary(write_tokenizer(tmp_path / "tokenizer"))


@pytest.fixture
def prepared_factory(tmp_path):
    def create(dimension=7, lengths=(64, 65, 66), teacher=True, columns=None):
        root = tmp_path / "parquet"
        root.mkdir()
        features = columns if columns is not None else feature_columns(dimension)
        teacher = (
            {"model_id": "fixture/teacher", "revision": "fixture-revision",
             "dimension": dimension}
            if teacher is True else copy.deepcopy(teacher)
        )
        records, arrays = [], []
        for index, (aa, length) in enumerate(zip("ACD", lengths)):
            values = np.arange(length * dimension, dtype=np.float32).reshape(length, dimension) + 1
            row = {
                "id": f"fixture-{index}:A", "protein_id": f"fixture-{index}", "chain": "A",
                "source": "atlas", "split": "train" if index == 0 else "validation",
                "sequence": aa * length, "residue_ids": [f"{i + 1}:" for i in range(length)],
                "cluster_id": f"cluster-{index}" if index == 0 else None,
                "embedding_file": f"{index}.parquet",
            }
            path = root / row["embedding_file"]
            columns = {
                "record_id": pa.array([row["id"]] * length),
                **{name: pa.array([row[name]] * length, type=pa.string())
                   for name in ("protein_id", "chain", "source", "split", "cluster_id")},
                "residue_index": pa.array(np.arange(length, dtype=np.int32)),
                "residue_id": pa.array(row["residue_ids"]),
                "amino_acid": pa.array(list(row["sequence"])),
                **{name: pa.array(values[:, i]) for i, name in enumerate(features)},
            }
            parquet_metadata = {
                b"embedding_format": b"residue-by-dimension-float32",
                b"embedding_dimension": str(dimension).encode(),
            }
            if teacher:
                for field, key in (("model_id", b"teacher_model"), ("revision", b"teacher_revision")):
                    if field in teacher:
                        parquet_metadata[key] = str(teacher[field]).encode()
            table = pa.table(columns).replace_schema_metadata(parquet_metadata)
            pq.write_table(table, path)
            records.append(row)
            arrays.append(values)
        metadata = {
            "embedding_format": "parquet_per_protein_v1",
            "embedding_schema": {"feature_columns": features},
        }
        if teacher is not None:
            metadata["structural_teacher"] = teacher
        payload = {"metadata": metadata, "records": records}
        manifest = root / "dataset.json"
        manifest.write_text(json.dumps(payload))
        return manifest, payload, arrays

    return create


@pytest.fixture
def sharded_factory(tmp_path):
    def create(
        train_lengths=(6, 7, 8, 9, 10),
        val_lengths=(5, 6),
        dimension=7,
        train_shards=2,
        include_metadata=True,
    ):
        root = tmp_path / "sharded"
        (root / "train").mkdir(parents=True)
        (root / "validation").mkdir(parents=True)
        alphabet = "ACDEFGHIKLMNPQRSTVWY"
        emb_type = pa.list_(pa.list_(pa.float32(), dimension))

        def write_split(split, lengths, start_order, num_shards):
            rows = []
            arrays = {}
            for idx, length in enumerate(lengths):
                order_idx = start_order + idx
                aa = alphabet[order_idx % len(alphabet)]
                # Unique sequence per record across train & validation.
                seq = (aa * (length - 1)) + alphabet[(order_idx + 1) % len(alphabet)]
                emb = (
                    np.arange(length * dimension, dtype=np.float32).reshape(length, dimension)
                    + (order_idx + 1) * 0.1
                )
                rec_id = f"{split}-{idx}:A"
                arrays[rec_id] = emb
                rows.append({
                    "order_index": order_idx,
                    "id": rec_id,
                    "protein_id": f"{split}-{idx}",
                    "chain": "A",
                    "source": "atlas",
                    "split": split,
                    "sequence": seq,
                    "length": length,
                    "residue_ids": [f"{i + 1}:" for i in range(length)],
                    "cluster_id": f"cluster-{order_idx}",
                    "ptm": 0.9,
                    "mean_plddt": 90.0,
                    "uniprot_accession": f"P{order_idx:05d}",
                    "coordinates_sha256": "0" * 64,
                    "embeddings": emb.tolist(),
                })
            chunks = np.array_split(rows, num_shards)
            for shard_idx, chunk in enumerate(chunks):
                chunk_list = list(chunk)
                if not chunk_list:
                    continue
                table = pa.table({
                    "order_index": pa.array([r["order_index"] for r in chunk_list], type=pa.int64()),
                    "id": pa.array([r["id"] for r in chunk_list], type=pa.string()),
                    "protein_id": pa.array([r["protein_id"] for r in chunk_list], type=pa.string()),
                    "chain": pa.array([r["chain"] for r in chunk_list], type=pa.string()),
                    "source": pa.array([r["source"] for r in chunk_list], type=pa.string()),
                    "split": pa.array([r["split"] for r in chunk_list], type=pa.string()),
                    "sequence": pa.array([r["sequence"] for r in chunk_list], type=pa.large_string()),
                    "length": pa.array([r["length"] for r in chunk_list], type=pa.int32()),
                    "residue_ids": pa.array([r["residue_ids"] for r in chunk_list], type=pa.list_(pa.string())),
                    "cluster_id": pa.array([r["cluster_id"] for r in chunk_list], type=pa.string()),
                    "ptm": pa.array([r["ptm"] for r in chunk_list], type=pa.float64()),
                    "mean_plddt": pa.array([r["mean_plddt"] for r in chunk_list], type=pa.float64()),
                    "uniprot_accession": pa.array([r["uniprot_accession"] for r in chunk_list], type=pa.string()),
                    "coordinates_sha256": pa.array([r["coordinates_sha256"] for r in chunk_list], type=pa.string()),
                    "embeddings": pa.array([r["embeddings"] for r in chunk_list], type=emb_type),
                })
                pq.write_table(table, root / split / f"part-{shard_idx:05d}.parquet")
            return arrays

        train_arrays = write_split("train", train_lengths, 0, train_shards)
        val_arrays = write_split("validation", val_lengths, len(train_lengths), 1)
        if include_metadata:
            (root / "dataset.json").write_text(json.dumps({
                "name": "miae_l_stage08_fixture",
                "teacher_model": "MiAE-L",
                "embedding_dim": dimension,
            }))
        return root, train_arrays, val_arrays

    return create
