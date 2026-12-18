"""Load retrieval protocol metadata, homology tables and GO scoring inputs."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

PROTOCOL_EXTRA_FILES = {
    "ec": (),
    "go": ("scoring_inputs.json.gz",),
}


def load_homology(
    path: str | Path, query_count: int, gallery_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load sorted query indices, gallery indices and sequence identities."""
    frame = pl.read_parquet(path)
    if frame.columns != ["query_index", "target_index", "identity"]:
        raise ValueError(f"Invalid homology table in {path}")
    query = frame["query_index"].to_numpy().astype(np.int64, copy=False)
    target = frame["target_index"].to_numpy().astype(np.int64, copy=False)
    identity = frame["identity"].to_numpy().astype(np.float32, copy=False)
    if (
        len(query) != len(target)
        or len(query) != len(identity)
        or np.any(query < 0)
        or np.any(query >= query_count)
        or np.any(target < 0)
        or np.any(target >= gallery_count)
        or not np.all(np.diff(query) >= 0)
        or not np.all(np.isfinite(identity))
        or np.any((identity < 0) | (identity > 1))
    ):
        raise ValueError(f"Invalid homology table in {path}")
    return query, target, identity


def _protocol_files(protocol: str, split: str) -> list[str]:
    return [f"{split}_homology.parquet", *PROTOCOL_EXTRA_FILES[protocol]]


def resolve_protocol_dir(
    source: str | Path,
    *,
    config_name: str | None = None,
    revision: str | None = None,
    split: str = "test",
) -> Path:
    """Resolve local protocol sidecars, downloading Hub sidecars when needed."""
    path = Path(source).expanduser()
    if path.is_dir():
        candidates = [path / "protocol"]
        if config_name is not None:
            candidates.append(path / config_name / "protocol")
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        raise FileNotFoundError(f"No protocol directory found under {path}")

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face Hub protocol sidecars require huggingface_hub"
        ) from exc

    kwargs = {"repo_id": str(source), "repo_type": "dataset"}
    if revision is not None:
        kwargs["revision"] = revision
    prefixes: list[str] = []
    if config_name is not None:
        prefixes.append(f"{config_name}/protocol")
    prefixes.append("protocol")
    for prefix in prefixes:
        try:
            manifest_path = hf_hub_download(
                filename=f"{prefix}/manifest.json",
                **kwargs,
            )
        except Exception as exc:
            from huggingface_hub.errors import EntryNotFoundError

            if not isinstance(exc, EntryNotFoundError):
                raise
            continue
        protocol_dir = Path(manifest_path).parent
        manifest = load_protocol(protocol_dir)
        protocol = manifest["task"]
        # Pin subsequent files to the revision resolved for the manifest.
        snapshot = next(
            (
                parent.name
                for parent in protocol_dir.parents
                if parent.parent.name == "snapshots"
            ),
            None,
        )
        pinned = {**kwargs, "revision": snapshot or revision}
        for filename in _protocol_files(protocol, split):
            hf_hub_download(filename=f"{prefix}/{filename}", **pinned)
        return protocol_dir
    raise FileNotFoundError(
        f"Could not download protocol/manifest.json for dataset '{source}'"
    )


def load_protocol(protocol_dir: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads((protocol_dir / "manifest.json").read_text())
    protocol = manifest.get("task")
    if protocol not in PROTOCOL_EXTRA_FILES:
        raise ValueError(f"Unknown retrieval protocol '{protocol}' in {protocol_dir}")
    return manifest


def load_scoring_inputs(path: str | Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        inputs = json.load(handle)
    if inputs.get("version") != 1 or "aspects" not in inputs:
        raise ValueError(f"Invalid GO scoring inputs in {path}")
    return inputs
