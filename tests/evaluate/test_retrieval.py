"""Synthetic parity checks for fixed-protocol retrieval scoring."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import logging
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from accelerate import Accelerator
from datasets import Dataset, DatasetDict

from modules.evaluate.src.dataset.loading import load_raw_evaluation_dataset
from modules.evaluate.src.runners import retrieval
from modules.evaluate.src.runners.pipeline import run_evaluation
from modules.evaluate.src.runners.retrieval import _extract_embeddings
from modules.evaluate.src.runners.runtime import Runtime
from modules.evaluate.src.tasks.registry import get_flat_task
from modules.evaluate.src.tasks.retrieval_ec import ec_accuracy
from modules.evaluate.src.tasks.retrieval_go import go_predictions, score_fmax
from modules.evaluate.src.tasks.retrieval_protocol import (
    load_protocol,
    normalize_embeddings,
    rank_cosine,
    resolve_protocol_dir,
)
from modules.evaluate.src.utils.config_utils import load_evaluation_config

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "modules/evaluate/configs"


def _reference_dir() -> Path:
    value = os.environ.get("AMPLIFY_RETRIEVAL_REFERENCE_DIR")
    if not value:
        pytest.skip("Set AMPLIFY_RETRIEVAL_REFERENCE_DIR to run external parity checks")
    path = Path(value)
    if not path.is_dir():
        pytest.skip(f"Reference evaluator directory not found: {path}")
    return path


def test_hub_protocol_download_pins_sidecars(monkeypatch, tmp_path):
    import huggingface_hub

    calls = []
    snapshot = tmp_path / "snapshots" / ("a" * 40)

    def download(*, repo_id, filename, repo_type, **kwargs):
        calls.append((filename, kwargs.get("revision")))
        path = snapshot / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if filename.endswith("manifest.json"):
            path.write_text(json.dumps({"task": "go"}))
        else:
            path.touch()
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    resolved = resolve_protocol_dir("org/suite", config_name="retrieval_go")
    assert resolved == snapshot / "retrieval_go" / "protocol"
    assert len(calls) == 4
    assert all(revision == "a" * 40 for _, revision in calls[1:])


def test_retrieval_task_is_not_flat_task():
    with pytest.raises(TypeError, match="structured scoring"):
        get_flat_task("retrieval")


def test_load_protocol_rejects_checksum_mismatch(tmp_path):
    for split in ("validation", "test"):
        (tmp_path / f"{split}_homology.parquet").write_bytes(b"data")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "task": "ec",
                "protocol_id": "synthetic",
                "default_identity_threshold": 0.3,
                "default_k": 1,
                "files": {
                    "validation_homology.parquet": "0" * 64,
                    "test_homology.parquet": "0" * 64,
                },
            }
        )
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_protocol(tmp_path)


def test_normalize_embeddings_rejects_1d_input():
    with pytest.raises(ValueError, match=r"shape \[N, D\]"):
        normalize_embeddings(torch.tensor([1.0, 2.0]))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            ["workspace.label_format=scalar", "workspace.num_labels=2"],
            "label_format='retrieval_labels'",
        ),
        (["steps.predict.test_subsets={sub: {col: 1}}"], "test_subsets"),
        (["steps.score.bootstrap_enabled=true"], "bootstrap"),
        (["steps.prepare.packed=true"], "packed"),
        (["steps.prepare.embedding_cache.layers=[0,-1]"], "final-layer"),
        (["steps.prepare.embedding_cache.dtype=float16"], "float32"),
        (["steps.prepare.embedding_cache.autocast_dtype=bfloat16"], "autocast_dtype"),
    ],
)
def test_validate_retrieval_config_rejects_unsupported_overrides(overrides, match):
    with pytest.raises(ValueError, match=match):
        load_evaluation_config(
            [CONFIGS_DIR / "config.yaml", CONFIGS_DIR / "datasets/retrieval_ec.yaml"],
            [
                "workspace.model_name=smoke",
                "workspace.model_repo_id=smoke",
                "workspace.run_id=smoke",
                *overrides,
            ],
        )


def test_non_retrieval_task_rejects_retrieval_config():
    with pytest.raises(ValueError, match="retrieval tasks only"):
        load_evaluation_config(
            [
                CONFIGS_DIR / "config.yaml",
                CONFIGS_DIR / "datasets/localization_prediction.yaml",
            ],
            [
                "workspace.model_name=smoke",
                "workspace.model_repo_id=smoke",
                "workspace.run_id=smoke",
                "steps.retrieval.k=5",
            ],
        )


@pytest.mark.parametrize("task", ["retrieval_ec", "retrieval_go"])
def test_retrieval_pipeline_writes_scores(
    tmp_path, monkeypatch, protein_tokenizer, task, caplog
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = tmp_path / task
    protocol = root / "protocol"
    protocol.mkdir(parents=True)
    table = pa.table(
        {
            "query_index": pa.array([], type=pa.int32()),
            "target_index": pa.array([], type=pa.int32()),
            "identity": pa.array([], type=pa.float32()),
        }
    )
    for split in ("validation", "test"):
        pq.write_table(table, protocol / f"{split}_homology.parquet")
    if task == "retrieval_go":
        data = {
            "terms": ["GO:1"],
            "aliases": {},
            "parents": [[]],
            "scored_terms": [0],
            "validation": {"p0": {"truth": [0], "excluded": []}},
            "test": {"p2": {"truth": [0], "excluded": []}},
        }
        with gzip.open(protocol / "scoring_inputs.json.gz", "wt") as file:
            json.dump({"version": 1, "aspects": {"biological_process": data}}, file)
    (protocol / "manifest.json").write_text(
        json.dumps(
            {
                "task": task.removeprefix("retrieval_"),
                "protocol_id": "synthetic",
                "default_identity_threshold": 0.3,
                "default_k": 1,
                "files": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in protocol.iterdir()
                },
            }
        )
    )
    term = "1.1.1.1" if task == "retrieval_ec" else "GO:1"
    gallery = Dataset.from_dict(
        {
            "id": ["p0", "p1", "p2"],
            "sequence": ["A", "C", "D"],
            "labels": [[term], [term], [term]],
            "gallery_row": [0, 1, 2],
        }
    )
    dataset = DatasetDict(
        {
            "gallery": gallery,
            "validation": gallery.select([0]),
            "test": gallery.select([2]),
        }
    )

    class Backbone(torch.nn.Module):
        config = SimpleNamespace(max_position_embeddings=32)

    checkpoint = os.environ.get("AMPLIFY_RETRIEVAL_SMOKE_MODEL")
    if not checkpoint:
        vectors_by_seq = {"A": [1.0, 0.0], "C": [0.8, 0.2], "D": [0.0, 1.0]}
        monkeypatch.setattr(retrieval, "load_tokenizer", lambda *a: protein_tokenizer)
        monkeypatch.setattr(retrieval, "build_backbone", lambda *a, **k: Backbone())
        monkeypatch.setattr(retrieval, "weights_fingerprint", lambda *a: "smoke")
        monkeypatch.setattr(
            retrieval,
            "_extract_embeddings",
            lambda model, tokenizer, sequences, accelerator, **kwargs: torch.tensor(
                [vectors_by_seq[s] for s in sequences]
            ),
        )
    config = load_evaluation_config(
        [CONFIGS_DIR / "config.yaml", CONFIGS_DIR / "datasets" / f"{task}.yaml"],
        [
            f"workspace.dataset_repo_id={root}",
            f"workspace.base_path={tmp_path / 'output'}",
            "workspace.model_name=smoke",
            f"workspace.model_repo_id={checkpoint or 'smoke'}",
            "workspace.run_id=smoke",
        ],
    )
    accelerator = Accelerator(cpu=not bool(checkpoint and torch.cuda.is_available()))
    caplog.set_level(logging.INFO, logger=retrieval.__name__)
    result = run_evaluation(config, Runtime(accelerator.device, accelerator), dataset)
    score = result.scores[None]
    run_root = result.evaluations[0].workspace.run_root
    assert score.scores_path == run_root / "run_manifest.json"
    assert score.long_path == run_root / "scores.parquet"
    assert score.long_path.exists()
    assert not pl.read_parquet(score.long_path).is_empty()
    manifest = json.loads((run_root / "run_manifest.json").read_text())
    assert manifest["score"]["scores"] == score.scores
    expected_keys = (
        {"validation_ec_accuracy", "test_ec_accuracy"}
        if task == "retrieval_ec"
        else {
            "validation_fmax_bp",
            "validation_fmax_cc",
            "validation_fmax_mf",
            "test_fmax_bp",
            "test_fmax_cc",
            "test_fmax_mf",
        }
    )
    assert set(score.scores) == expected_keys
    assert manifest["retrieval"] == {
        "protocol_id": "synthetic",
        "k": 1,
        "identity": 0.3,
    }
    assert (run_root / "validation_predictions.parquet").exists()
    assert (run_root / "test_predictions.parquet").exists()
    assert result.predictions[None].predictions_path == run_root / "test_predictions.parquet"
    for split in ("validation", "test"):
        gallery_count = 2 if task == "retrieval_go" and split == "validation" else 3
        assert (
            f"Starting {task} {split} retrieval: 1 queries, "
            f"{gallery_count} gallery proteins" in caplog.text
        )
        assert f"Scoring {task} {split} predictions" in caplog.text
        assert f"Completed {task} {split} scoring:" in caplog.text
    assert f"Retrieval results written to {run_root}" in caplog.text


def test_retrieval_extracts_with_protein_tokenizer(protein_tokenizer):
    class Backbone(torch.nn.Module):
        def forward(self, input_ids, attention_mask, **kwargs):
            assert input_ids.shape[1] <= 16
            return type("Output", (), {"last_hidden_state": input_ids.unsqueeze(-1)})()

    embeddings = _extract_embeddings(
        Backbone(),
        protein_tokenizer,
        ["A" * 30, "AC"],
        Accelerator(cpu=True),
        batch_size=2,
        max_length=16,
    )
    assert embeddings.shape == (2, 1)
    assert torch.isfinite(embeddings).all()


def test_retrieval_truncation_is_deterministic(protein_tokenizer):
    class Backbone(torch.nn.Module):
        def forward(self, input_ids, attention_mask, **kwargs):
            return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1))

    sequence = "A" * 14 + "C" * 30
    embedding = _extract_embeddings(
        Backbone(),
        protein_tokenizer,
        [sequence],
        Accelerator(cpu=True),
        batch_size=1,
        max_length=16,
    )
    assert embedding.item() == protein_tokenizer.convert_tokens_to_ids("A")


def test_retrieval_runner_clamps_max_length_without_mutating_config(
    tmp_path, monkeypatch, protein_tokenizer
):
    class Backbone(torch.nn.Module):
        config = SimpleNamespace(max_position_embeddings=16)

        def forward(self, input_ids, attention_mask, **kwargs):
            assert input_ids.shape[1] <= 16
            return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1))

    (tmp_path / "manifest.json").write_text(
        '{"default_identity_threshold": 0.3, "default_k": 3}'
    )
    monkeypatch.setattr(retrieval, "resolve_protocol_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(
        retrieval,
        "load_protocol",
        lambda *a: {
            "task": "ec",
            "default_identity_threshold": 0.3,
            "default_k": 3,
        },
    )
    monkeypatch.setattr(retrieval, "load_tokenizer", lambda *a: protein_tokenizer)
    monkeypatch.setattr(retrieval, "build_backbone", lambda *a, **k: Backbone())
    monkeypatch.setattr(retrieval, "weights_fingerprint", lambda *a: "test")

    class ExtractionComplete(Exception):
        pass

    def extract_then_stop(**kwargs):
        assert kwargs["extract"]().shape == (1, 1)
        raise ExtractionComplete

    monkeypatch.setattr(retrieval, "_load_embeddings", extract_then_stop)
    prepare = SimpleNamespace(
        max_length=32,
        embedding_batch_size=1,
        embedding_cache=SimpleNamespace(max_cache_gb=1, cache_policy="off"),
    )
    config = SimpleNamespace(
        steps=SimpleNamespace(
            prepare=prepare,
            retrieval=SimpleNamespace(identity=None, k=None),
            score=SimpleNamespace(metrics=None),
        ),
        seed=1,
    )
    workspace = SimpleNamespace(
        dataset_repo_id=str(tmp_path),
        dataset_name="retrieval_ec",
        task_type="retrieval",
        config=SimpleNamespace(
            dataset_config_name="retrieval_ec", dataset_revision=None
        ),
        model_repo_id="dummy",
        model_name="dummy",
        model_kwargs={},
        embeddings_path=tmp_path / "cache",
    )
    dataset = DatasetDict(
        {"gallery": Dataset.from_dict({"id": ["p1"], "sequence": ["A" * 30]})}
    )
    with pytest.raises(ExtractionComplete):
        retrieval.run_retrieval_evaluation(
            config, workspace, Accelerator(cpu=True), dataset=dataset
        )
    assert prepare.max_length == 32


def test_local_retrieval_suite_root_loading(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    task_dir = tmp_path / "retrieval_ec"
    (task_dir / "data").mkdir(parents=True)
    table = pa.table(
        {
            "id": ["Q1"],
            "sequence": ["AC"],
            "labels": [["1.1.1.1"]],
            "raw_ec_number": ["1.1.1.1"],
            "gallery_row": pa.array([0], type=pa.int32()),
            "split": ["gallery"],
        }
    )
    pq.write_table(table, task_dir / "data" / "gallery-00000-of-00001.parquet")

    dataset = load_raw_evaluation_dataset(
        tmp_path,
        config_name="retrieval_ec",
    )
    assert len(dataset["gallery"]) == 1


def test_ec_synthetic_ranking_and_before_topk_homology():
    vectors = torch.tensor(
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0]],
        dtype=torch.float32,
    )
    query_rows = np.array([0, 2], dtype=np.int64)
    homology = (
        np.array([0, 0, 2], dtype=np.int64),
        np.array([1, 3, 3], dtype=np.int64),
        np.array([0.8, 0.3, 0.9], dtype=np.float32),
    )
    batches = rank_cosine(
        vectors,
        query_rows,
        np.arange(4, dtype=np.int64),
        homology,
        0.3,
        exclude_self=True,
    )
    labels = [["1.1.1.1"], ["1.1.1.2"], ["1.1.1.1"], ["1.1.1.3"]]
    result = ec_accuracy(batches, labels, query_rows, k=1)
    assert result["accuracy"] == 0.5
    assert result["scored_queries"] == 2


def test_go_cafa_fmax_matches_reference_cafa_score_synthetic():
    reference_path = _reference_dir() / "cafa_score.py"
    if not reference_path.exists():
        pytest.skip("External reference cafa_score.py is unavailable")
    spec = importlib.util.spec_from_file_location(
        "reference_cafa_score", reference_path
    )
    assert spec is not None and spec.loader is not None
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)

    aspects = {
        "biological_process": {
            "terms": ["GO:1", "GO:2"],
            "aliases": {},
            "parents": [[], [0]],
            "scored_terms": [0, 1],
            "validation": {
                "p1": {"truth": [1], "excluded": []},
                "p2": {"truth": [], "excluded": []},
            },
            "test": {},
        }
    }
    predictions = [("p1", "GO:2", 0.8), ("p2", "GO:1", 0.9)]
    ours = score_fmax(predictions, aspects, "validation")
    theirs = reference.score_fmax(predictions, aspects, "validation")
    assert ours == {f"fmax_{k.lower()}": v for k, v in theirs.items()}


@pytest.mark.parametrize("split", ["validation", "test"])
@pytest.mark.parametrize("task", ["ec", "go"])
def test_synthetic_reference_retrieval_parity(split, task, monkeypatch):
    root = _reference_dir()
    if not (root / "evaluate.py").exists():
        pytest.skip("External reference evaluator is unavailable")

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    cafa = load("reference_cafa", root / "cafa_score.py")
    monkeypatch.setitem(sys.modules, "cafa_score", cafa)
    reference = load("reference_retrieval", root / "evaluate.py")

    vectors = torch.tensor(
        [[1.0, 0.1], [0.9, 0.2], [0.7, 0.3], [0.2, 0.9], [0.1, 1.0], [-1.0, 0.0]],
        dtype=torch.float32,
    )
    normalized = vectors / vectors.norm(dim=1, keepdim=True)
    query_rows = np.array([0, 4], dtype=np.int64)
    gallery_rows = (
        np.array([1, 2, 3, 5])
        if task == "go" and split == "validation"
        else np.arange(6)
    )
    query_index = np.array([0, 1], dtype=np.int64)
    targets = np.array([0, 2], dtype=np.int64)
    identity = np.array([0.3, 0.8], dtype=np.float32)
    homology = (query_index, targets, identity)
    reference_homology = (np.array([0, 1, 2]), targets, identity)
    args = SimpleNamespace(k=1, identity=0.3)
    if task == "ec":
        labels = [["1.1.1.1"], ["1.1.1.1"], ["1.1.1.2"], [], ["1.1.1.1"], ["1.1.1.2"]]
        expected = reference.ec_accuracy(
            reference.rank_cosine(
                normalized, query_rows, None, reference_homology, args.identity
            ),
            labels,
            query_rows,
            args.k,
        )
        actual = ec_accuracy(
            rank_cosine(
                vectors, query_rows, None, homology, args.identity, exclude_self=True
            ),
            labels,
            query_rows,
            args.k,
        )
        assert actual == expected
        return

    class Term:
        def __init__(self, term, namespace):
            self.id, self.namespace, self.parents, self.relationship = (
                term,
                namespace,
                set(),
                {},
            )

    parent, child = Term("GO:1", "biological_process"), Term(
        "GO:2", "biological_process"
    )
    child.parents = {parent}
    dag = {"GO:1": parent, "GO:2": child, "GO:ALT": child}
    module = types.ModuleType("goatools.obo_parser")
    module.GODag = lambda *a, **k: dag
    monkeypatch.setitem(sys.modules, "goatools", types.ModuleType("goatools"))
    monkeypatch.setitem(sys.modules, "goatools.obo_parser", module)
    ids = [f"p{i}" for i in range(6)]
    labels = [
        ["GO:1", "GO:2"],
        ["GO:ALT", "GO:1"],
        ["GO:2"],
        ["GO:1"],
        ["GO:2"],
        ["GO:1"],
    ]
    query_ids = [ids[i] for i in query_rows]
    gallery_ids = [ids[i] for i in gallery_rows]
    gallery_labels = [labels[i] for i in gallery_rows]
    aspects = {
        "biological_process": {
            "terms": ["GO:1", "GO:2"],
            "aliases": {"GO:ALT": [1]},
            "parents": [[], [0]],
            "scored_terms": [0, 1],
            split: {q: {"truth": [1], "excluded": []} for q in query_ids},
        }
    }
    inputs = {"aspects": aspects}
    expected = list(
        reference.go_predictions(
            None,
            reference.rank_cosine(normalized, query_rows, gallery_rows),
            query_ids,
            gallery_ids,
            dict(zip(ids, labels)),
            reference_homology,
            args,
        )
    )
    actual = list(
        go_predictions(
            vectors,
            query_ids,
            query_rows,
            gallery_rows,
            gallery_labels,
            homology,
            inputs,
            k=1,
            identity=0.3,
        )
    )
    assert actual == expected
    theirs = cafa.score_fmax(expected, aspects, split)
    assert score_fmax(actual, aspects, split) == {
        f"fmax_{k.lower()}": v for k, v in theirs.items()
    }
