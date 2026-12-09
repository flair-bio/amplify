"""Optional LoRA adapters on the student's linear layers, merged on export."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.utils import parametrize

from modules.post_train.src.config import LoRAConfig


class LoRA(nn.Module):
    """Parametrizes a frozen weight as ``W + alpha / rank * B @ A``."""

    def __init__(self, weight: torch.Tensor, rank: int, alpha: float) -> None:
        super().__init__()
        out_features, in_features = weight.shape
        self.lora_a = nn.Parameter(weight.new_empty(rank, in_features))
        # B starts at zero, so training starts from the unchanged student.
        self.lora_b = nn.Parameter(weight.new_zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight + self.scale * (self.lora_b @ self.lora_a)


def add_lora(student: nn.Module, config: LoRAConfig) -> int:
    """Freeze the student and adapt the targeted linear layers in place."""
    # Parametrizing the weight (not wrapping the layer) keeps parameter names and
    # also covers native code paths that read ``.weight`` directly.
    targets = [
        module
        for name, module in student.named_modules()
        if isinstance(module, nn.Linear)
        and name.rsplit(".", 1)[-1] in config.target_modules
    ]
    if not targets:
        raise ValueError(
            f"lora.target_modules matched no linear layers: {config.target_modules}"
        )
    student.requires_grad_(False)
    for module in targets:
        parametrize.register_parametrization(
            module, "weight", LoRA(module.weight, config.rank, config.alpha)
        )
    return len(targets)


def merged_state_dict(student: nn.Module) -> dict[str, torch.Tensor]:
    """Plain state dict with adapters folded in; the live model is unchanged."""
    state = {
        name: value
        for name, value in student.state_dict().items()
        if ".parametrizations." not in name
    }
    for name, module in student.named_modules():
        if parametrize.is_parametrized(module, "weight"):
            state[f"{name}.weight"] = module.weight.detach()
    return state
