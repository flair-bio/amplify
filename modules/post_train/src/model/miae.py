"""Frozen MiAE-L encoding from a local checkpoint using TEDBench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray


def _read_model_config(checkpoint: Path) -> dict[str, Any]:
    if (
        not (checkpoint / "config.json").is_file()
        or not (checkpoint / "pytorch_model.bin").is_file()
    ):
        raise FileNotFoundError(f"Incomplete local MiAE-L checkpoint: {checkpoint}")

    config = json.loads((checkpoint / "config.json").read_text())
    model_config = config.get("model")
    if (
        config.get("_model_class") != "miae"
        or not isinstance(model_config, dict)
        or model_config.get("_target_") != "tedbench.model.miae_model"
        or model_config.get("name") not in {"miae_l", "mae_large"}
        or model_config.get("use_seq_input") is not False
        or model_config.get("masking_strategy", "fixed")
        not in {"fixed", "random", "span", "uniform", "alternating"}
        or type(model_config.get("use_inverse_folding_loss", True)) is not bool
        or set(model_config)
        - {
            "_target_",
            "name",
            "use_seq_input",
            "masking_strategy",
            "use_inverse_folding_loss",
        }
    ):
        raise ValueError("Expected the structure-only MiAE-L configuration.")
    return model_config


class MiAEEncoder:
    def __init__(self, checkpoint: Path, device: torch.device) -> None:
        checkpoint = checkpoint.expanduser().resolve(strict=True)
        model_config = _read_model_config(checkpoint)
        from omegaconf import OmegaConf
        from tedbench.model import MiAE

        teacher_config = OmegaConf.create(
            {"model": model_config, "mask_ratio": 0.0, "noise": 0.0}
        )
        with torch.random.fork_rng(devices=[]):
            wrapper = MiAE(teacher_config)
        wrapper.load_state_dict(
            torch.load(
                checkpoint / "pytorch_model.bin",
                map_location="cpu",
                weights_only=True,
            ),
            strict=True,
        )
        self.device = device
        self.model = wrapper.model.eval().requires_grad_(False).to(device)
        self.embedding_dim = self.model.cls_token.shape[-1]
        if self.model.seq_embed is not None or self.embedding_dim != 1024:
            raise ValueError("Expected the 1024-dimensional structure-only encoder.")

    @torch.inference_mode()
    def encode_batch(
        self, coordinate_batch: list[NDArray[np.float32]]
    ) -> list[torch.Tensor]:
        if not coordinate_batch:
            raise ValueError("Cannot encode an empty protein batch.")
        coordinates, lengths = [], []
        for item in coordinate_batch:
            value = np.asarray(item, dtype=np.float32)
            if value.ndim != 3 or value.shape[1:] != (3, 3) or value.shape[0] == 0:
                raise ValueError(
                    "Expected nonempty N/CA/C coordinates of shape [L,3,3]."
                )
            coordinates.append(value)
            lengths.append(value.shape[0])

        max_length = max(lengths)
        padded_cpu = torch.empty(
            (len(coordinates), max_length, 3, 3),
            dtype=torch.float32,
            pin_memory=self.device.type == "cuda",
        )
        for index, (value, length) in enumerate(zip(coordinates, lengths, strict=True)):
            padded_cpu[index, :length] = torch.from_numpy(value)
            if length < max_length:
                padded_cpu[index, length:] = padded_cpu[index, length - 1]
        padded = padded_cpu.to(self.device, non_blocking=self.device.type == "cuda")
        length_tensor = torch.as_tensor(lengths, device=self.device)
        valid = torch.arange(max_length, device=self.device).unsqueeze(0) < (
            length_tensor.unsqueeze(1)
        )
        indices = torch.arange(max_length, device=self.device).expand(
            len(coordinates), -1
        )
        n = padded[:, :, 0] - padded[:, :, 1]
        c = padded[:, :, 2] - padded[:, :, 1]
        valid_coordinates = (
            torch.isfinite(padded).all()
            & (padded.abs().max() < 1e6)
            & (torch.linalg.cross(n, c).norm(dim=-1) >= 1e-6).all()
        )
        if not bool(valid_coordinates):
            raise ValueError("Backbone frames must be finite and nondegenerate.")
        with torch.autocast(self.device.type, enabled=False):
            features = self.model.forward_encoder_with_masked_ids(
                padded,
                valid,
                indices,
                sequence_id=None,
                seq_tokens=None,
                ids_masked=None,
            )
        target_features = features[:, 1 : max_length + 1].float()
        valid_targets = (torch.isfinite(target_features).all(dim=-1) | ~valid).all() & (
            (torch.linalg.vector_norm(target_features, dim=-1) > 0) | ~valid
        ).all()
        if not bool(valid_targets):
            raise ValueError("MiAE-L targets contain nonfinite or zero vectors.")
        results: list[torch.Tensor] = []
        with torch.inference_mode(False):
            for index, length in enumerate(lengths):
                results.append(features[index, 1 : length + 1].float().clone())
        return results
