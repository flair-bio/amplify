"""Fixed-protocol retrieval runner for EC and GO benchmarks."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from accelerate import Accelerator
from datasets import DatasetDict
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from modules.evaluate.src.artifacts.cache import (
    EmbeddingCache,
    embedding_cache_key,
    weights_fingerprint,
)
from modules.evaluate.src.artifacts.files import write_parquet
from modules.evaluate.src.artifacts.manifests import update_run_manifest
from modules.evaluate.src.artifacts.reports import publish_scores
from modules.evaluate.src.artifacts.results import (
    EvaluationMetadata,
    EvaluationResult,
    PipelineResult,
    PredictOutput,
    ScoreOutput,
)
from modules.evaluate.src.artifacts.workspace import EvaluationWorkspace
from modules.evaluate.src.config import EvaluationConfig
from modules.evaluate.src.dataset.loading import load_raw_evaluation_dataset
from modules.evaluate.src.metrics.tables import build_long_df
from modules.evaluate.src.model.embeddings import (
    pool_hidden_states,
    residue_attention_mask,
)
from modules.evaluate.src.model.factory import build_backbone, load_tokenizer
from modules.evaluate.src.tasks.retrieval_ec import ec_predictions
from modules.evaluate.src.tasks.retrieval_go import (
    go_predictions,
    load_scoring_inputs,
    score_fmax,
)
from modules.evaluate.src.tasks.retrieval_protocol import (
    PROTOCOL_METRICS,
    load_homology,
    load_protocol,
    rank_cosine,
    resolve_protocol_dir,
    validate_retrieval_pipeline,
)
from modules.evaluate.src.utils.config_utils import dataset_source_identity

logger = logging.getLogger(__name__)


def _extract_embeddings(
    model: torch.nn.Module,
    tokenizer: Any,
    sequences: list[str],
    accelerator: Accelerator,
    *,
    batch_size: int,
    max_length: int,
) -> torch.Tensor:
    model.eval()
    tokenize_options: dict[str, Any] = {}
    if "random_truncate" in inspect.signature(tokenizer.__call__).parameters:
        tokenize_options["random_truncate"] = False
    rows: list[torch.Tensor] = []
    dataloader = DataLoader(sequences, batch_size=batch_size, shuffle=False)
    for batch in tqdm(dataloader, desc="Embedding proteins", unit="batch"):
        encoded = tokenizer(
            list(batch),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            **tokenize_options,
        )
        encoded = {key: value.to(accelerator.device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model(**encoded)
        mask = residue_attention_mask(
            encoded["input_ids"], encoded["attention_mask"], tokenizer
        )
        pooled = pool_hidden_states(output.last_hidden_state, mask, "mean")
        rows.append(pooled.cpu())
    return torch.cat(rows, dim=0)


def _load_embeddings(
    *,
    cache: EmbeddingCache,
    cache_key: str,
    split: str,
    ids: list[str],
    extract: Callable[[], torch.Tensor],
    cache_policy: str = "reuse",
) -> torch.Tensor:
    if cache_policy == "reuse" and cache.exists(split, cache_key):
        embeddings, cached_ids, _ = cache.read(split, cache_key)
        if cached_ids != ids:
            raise ValueError(
                f"Cached retrieval embedding IDs differ for split '{split}'"
            )
        return embeddings
    embeddings = extract()
    if embeddings.shape[0] != len(ids):
        raise ValueError(f"Retrieval embedding count mismatch for split '{split}'")
    if cache_policy != "off" and cache.fits_budget(
        len(ids), embeddings.shape[1], "float32"
    ):
        cache.write(
            split,
            cache_key,
            embeddings,
            ids,
            torch.zeros(len(ids), dtype=torch.float32),
        )
    return embeddings


def _evaluate_ec_splits(
    dataset: DatasetDict,
    protocol_dir: Path,
    gallery_vectors: torch.Tensor,
    gallery_ids: list[str],
    gallery_labels: list[list[str]],
    *,
    device: torch.device,
    k: int,
    identity: float,
) -> tuple[dict[str, float | None], dict[str, pl.DataFrame]]:
    all_scores: dict[str, float | None] = {}
    split_predictions: dict[str, pl.DataFrame] = {}
    device_vectors = gallery_vectors.to(device)
    combined_gallery_rows = np.arange(len(gallery_vectors), dtype=np.int64)
    for split in ("validation", "test"):
        frame = dataset[split]
        query_rows = np.asarray(list(frame["gallery_row"]), dtype=np.int64)
        if any(
            gallery_ids[int(row)] != query_id
            for row, query_id in zip(query_rows, frame["id"], strict=True)
        ):
            raise ValueError(f"{split} query IDs do not match gallery rows")
        homology = load_homology(
            protocol_dir / f"{split}_homology.parquet",
            len(query_rows),
            len(gallery_vectors),
        )
        logger.info(
            "Starting retrieval_ec %s retrieval: %d queries, %d gallery proteins (k=%d, identity=%s)",
            split,
            len(query_rows),
            len(combined_gallery_rows),
            k,
            identity,
        )
        batches = rank_cosine(
            device_vectors,
            query_rows,
            combined_gallery_rows,
            homology,
            identity,
            exclude_self=True,
        )
        predictions = list(ec_predictions(batches, gallery_labels, query_rows, k))
        logger.info("Scoring retrieval_ec %s predictions", split)
        correct = [value for _, value in predictions if value is not None]
        all_scores[f"{split}_ec_accuracy"] = (
            float(np.mean(correct, dtype=np.float32)) if correct else None
        )
        logger.info(
            "Completed retrieval_ec %s scoring: ec_accuracy=%s",
            split,
            all_scores[f"{split}_ec_accuracy"],
        )
        split_predictions[split] = pl.DataFrame(
            {
                "id": list(frame["id"]),
                "prediction": [value for value, _ in predictions],
                "label": [list(value) for value in frame["labels"]],
                "correct": [value for _, value in predictions],
            }
        )
    return all_scores, split_predictions


def _evaluate_go_splits(
    dataset: DatasetDict,
    protocol_dir: Path,
    gallery_vectors: torch.Tensor,
    gallery_ids: list[str],
    gallery_labels: list[list[str]],
    split_embeddings: Callable[[str], tuple[torch.Tensor, Any]],
    *,
    device: torch.device,
    k: int,
    identity: float,
) -> tuple[dict[str, float | None], dict[str, pl.DataFrame]]:
    scoring = load_scoring_inputs(protocol_dir / "scoring_inputs.json.gz")
    all_scores: dict[str, float | None] = {}
    split_predictions: dict[str, pl.DataFrame] = {}
    for split in ("validation", "test"):
        frame = dataset[split]
        if split == "validation":
            query_rows = np.asarray(list(frame["gallery_row"]), dtype=np.int64)
            if any(
                gallery_ids[int(row)] != query_id
                for row, query_id in zip(query_rows, frame["id"], strict=True)
            ):
                raise ValueError("validation query IDs do not match gallery rows")
            held_out = np.setdiff1d(
                np.arange(len(gallery_vectors), dtype=np.int64),
                query_rows,
            )
            combined = gallery_vectors
            gallery_rows = held_out
            gallery_labels_for_split = [
                gallery_labels[index] for index in held_out.tolist()
            ]
        else:
            query_vectors, _ = split_embeddings(split)
            unique_query_vectors: list[torch.Tensor] = []
            query_rows_list: list[int] = []
            next_row = len(gallery_vectors)
            for row, gallery_row in zip(query_vectors, frame["gallery_row"]):
                if gallery_row is not None:
                    query_rows_list.append(int(gallery_row))
                else:
                    query_rows_list.append(next_row)
                    unique_query_vectors.append(row.unsqueeze(0))
                    next_row += 1
            combined = (
                torch.cat([gallery_vectors, *unique_query_vectors], dim=0)
                if unique_query_vectors
                else gallery_vectors
            )
            gallery_rows = np.arange(len(gallery_vectors), dtype=np.int64)
            query_rows = np.asarray(query_rows_list, dtype=np.int64)
            gallery_labels_for_split = gallery_labels
        homology = load_homology(
            protocol_dir / f"{split}_homology.parquet",
            len(query_rows),
            len(gallery_rows),
        )
        logger.info(
            "Starting retrieval_go %s retrieval: %d queries, %d gallery proteins (k=%d, identity=%s)",
            split,
            len(query_rows),
            len(gallery_rows),
            k,
            identity,
        )
        triples = list(
            go_predictions(
                combined.to(device),
                list(frame["id"]),
                query_rows,
                gallery_rows,
                gallery_labels_for_split,
                homology,
                scoring,
                k=k,
                identity=identity,
            )
        )
        logger.info("Scoring retrieval_go %s predictions", split)
        fmax = score_fmax(triples, scoring["aspects"], split)
        all_scores.update({f"{split}_{name}": value for name, value in fmax.items()})
        logger.info("Completed retrieval_go %s scoring: %s", split, fmax)
        split_predictions[split] = pl.DataFrame(
            triples,
            schema={"id": pl.String, "term": pl.String, "prediction": pl.Float64},
            orient="row",
        )
    return all_scores, split_predictions


def run_retrieval_evaluation(
    config: EvaluationConfig,
    workspace: EvaluationWorkspace,
    accelerator: Accelerator,
    *,
    dataset: DatasetDict | None = None,
    subsets: dict[str, DatasetDict] | None = None,
) -> PipelineResult:
    validate_retrieval_pipeline(num_processes=accelerator.num_processes)
    source = workspace.dataset_repo_id or workspace.dataset_name
    if dataset is None:
        dataset = load_raw_evaluation_dataset(
            source,
            config_name=workspace.config.dataset_config_name,
            revision=workspace.config.dataset_revision,
        )

    protocol_dir = resolve_protocol_dir(
        source,
        config_name=workspace.config.dataset_config_name,
        revision=workspace.config.dataset_revision,
    )
    manifest = load_protocol(protocol_dir)
    protocol = manifest["task"]
    expected_metrics = PROTOCOL_METRICS[protocol]
    if (
        config.steps.score.metrics is not None
        and frozenset(config.steps.score.metrics) != expected_metrics
    ):
        raise ValueError(
            f"Retrieval protocol '{protocol}' reports fixed metrics {sorted(expected_metrics)}"
        )
    identity = config.steps.predict.retrieval.identity
    if identity is None:
        identity = manifest["default_identity_threshold"]
    k = config.steps.predict.retrieval.k or manifest["default_k"]
    if "supported_ks" in manifest and k not in manifest["supported_ks"]:
        raise ValueError(
            f"Unsupported retrieval k={k}; choose from {manifest['supported_ks']}"
        )
    if (
        "supported_identity_thresholds" in manifest
        and identity not in manifest["supported_identity_thresholds"]
    ):
        raise ValueError(
            f"Unsupported identity threshold {identity}; choose from {manifest['supported_identity_thresholds']}"
        )

    model_id = workspace.model_repo_id or workspace.model_name
    tokenizer = load_tokenizer(model_id)
    model = build_backbone(model_id, **workspace.model_kwargs).to(accelerator.device)
    model_fingerprint = weights_fingerprint(model)
    prepare = config.steps.prepare
    max_length = prepare.max_length
    max_positions = getattr(model.config, "max_position_embeddings", None)
    if max_positions is not None:
        # Tokenizer max_length includes its special tokens.
        max_length = min(max_length, max_positions)
    cache = EmbeddingCache(
        workspace.embeddings_path,
        prepare.embedding_cache.max_cache_gb,
    )
    dataset_id = dataset_source_identity(
        str(source),
        workspace.config.dataset_config_name,
        workspace.config.dataset_revision,
    )

    def split_embeddings(split: str) -> tuple[torch.Tensor, Any]:
        frame = dataset[split]
        ids = list(frame["id"])
        sequences = list(frame["sequence"])
        key = embedding_cache_key(
            model_id=model_id,
            dataset_id=dataset_id,
            split=split,
            max_length=max_length,
            random_truncate=False,
            seed=config.seed,
            pooling="mean",
            dtype="float32",
            layers=[-1],
            model_fingerprint=model_fingerprint,
            dataset_fingerprint=getattr(frame, "_fingerprint", None),
            autocast_dtype="float32",
            normalize_before_pooling=False,
        )
        embeddings = _load_embeddings(
            cache=cache,
            cache_key=key,
            split=split,
            ids=ids,
            cache_policy=prepare.embedding_cache.cache_policy,
            extract=lambda: _extract_embeddings(
                model,
                tokenizer,
                sequences,
                accelerator,
                batch_size=prepare.embedding_batch_size,
                max_length=max_length,
            ),
        )
        return embeddings, frame

    gallery_vectors, gallery = split_embeddings("gallery")
    gallery_ids = list(gallery["id"])
    gallery_labels = [list(value) for value in gallery["labels"]]

    if protocol == "ec":
        all_scores, split_predictions = _evaluate_ec_splits(
            dataset,
            protocol_dir,
            gallery_vectors,
            gallery_ids,
            gallery_labels,
            device=accelerator.device,
            k=k,
            identity=identity,
        )
    else:
        all_scores, split_predictions = _evaluate_go_splits(
            dataset,
            protocol_dir,
            gallery_vectors,
            gallery_ids,
            gallery_labels,
            split_embeddings,
            device=accelerator.device,
            k=k,
            identity=identity,
        )

    metadata = EvaluationMetadata(
        model_name=workspace.model_name,
        model_repo_id=workspace.model_repo_id,
        dataset_name=workspace.dataset_name,
        dataset_repo_id=workspace.dataset_repo_id,
        dataset_config_name=workspace.config.dataset_config_name,
        dataset_revision=workspace.config.dataset_revision,
        task_type=workspace.task_type,
        split="test",
        seed=config.seed,
        head_type=None,
        variant=workspace.variant,
    )

    test_predictions_path: Path | None = None
    if config.steps.predict.persist_to_disk:
        for split, frame in split_predictions.items():
            path = write_parquet(
                frame, workspace.run_root / f"{split}_predictions.parquet"
            )
            if split == "test":
                test_predictions_path = path

    predict = PredictOutput(
        metadata=metadata,
        predictions=split_predictions.get(
            "test", pl.DataFrame(schema={"id": pl.String})
        ),
        predictions_path=test_predictions_path,
        config=config.steps.predict.model_dump(mode="json"),
    )

    numeric_scores = {
        name: value for name, value in all_scores.items() if value is not None
    }
    score_output = ScoreOutput(
        scores=all_scores,  # type: ignore[arg-type]
        metadata=metadata,
        config={
            **config.steps.score.model_dump(mode="json"),
            "protocol_id": manifest["protocol_id"],
            "k": k,
            "identity": identity,
        },
        long_df=build_long_df(metadata, numeric_scores, None, None),
    )
    published = publish_scores(
        config.steps.score,
        workspace,
        score_output,
        {},
        seed=config.seed,
    )
    update_run_manifest(
        workspace.run_manifest_path,
        "retrieval",
        {
            "protocol_id": manifest["protocol_id"],
            "k": k,
            "identity": identity,
        },
    )
    logger.info("Retrieval results written to %s", workspace.run_root)
    return PipelineResult([EvaluationResult(workspace, predict, published)])
