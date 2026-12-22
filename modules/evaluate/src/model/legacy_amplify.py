"""Inference adapter for the original AMPLIFY B/C checkpoint format."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from safetensors.torch import load_model
from torch import nn
from torch.nn.functional import scaled_dot_product_attention
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.modeling_outputs import BaseModelOutput


class LegacyBlock(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.heads = config.num_attention_heads
        self.head_dim = hidden // self.heads
        intermediate = 8 * ((int(2 * config.intermediate_size / 3) + 7) // 8)
        self.qkv = nn.Linear(hidden, hidden * 3, bias=False)
        self.wo = nn.Linear(hidden, hidden, bias=False)
        self.c_fc = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.mlp_c_proj = nn.Linear(intermediate, hidden, bias=False)
        self.attention_norm = nn.RMSNorm(hidden, config.norm_eps)
        self.ffn_norm = nn.RMSNorm(hidden, config.norm_eps)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor, freqs: torch.Tensor
    ) -> torch.Tensor:
        batch, length, hidden = x.shape
        q, k, v = (
            self.qkv(self.attention_norm(x))
            .reshape(batch, length, self.heads, self.head_dim * 3)
            .chunk(3, dim=-1)
        )

        def rotate(tensor: torch.Tensor) -> torch.Tensor:
            pairs = torch.view_as_complex(
                tensor.float().reshape(batch, length, self.heads, -1, 2)
            )
            return torch.view_as_real(pairs * freqs.unsqueeze(2)).flatten(3).to(x.dtype)

        q, k = rotate(q), rotate(k)
        attn = scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attention_mask[:, None, None, :].bool(),
            dropout_p=0.0,
        )
        x = x + self.wo(attn.transpose(1, 2).reshape(batch, length, hidden))
        u, v = self.c_fc(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.mlp_c_proj(u * torch.nn.functional.silu(v))


class LegacyAmplify(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.encoder = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.transformer_encoder = nn.ModuleList(
            LegacyBlock(config) for _ in range(config.num_hidden_layers)
        )
        self.layer_norm = nn.RMSNorm(config.hidden_size, config.norm_eps)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        **_: Any,
    ) -> BaseModelOutput:
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)
            position_ids = position_ids.expand_as(input_ids)
        dim = self.config.hidden_size // self.config.num_attention_heads
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, dim, 2, device=input_ids.device).float() / dim)
        )
        angles = position_ids.float().unsqueeze(-1) * inv_freq
        freqs = torch.polar(torch.ones_like(angles), angles)
        x = self.encoder(input_ids)
        for layer in self.transformer_encoder:
            x = layer(x, attention_mask, freqs)
        return BaseModelOutput(last_hidden_state=self.layer_norm(x))


def load_legacy_amplify(model_id: str) -> LegacyAmplify | None:
    path = Path(model_id)
    config_path = path / "config.json"
    if not config_path.is_file():
        return None
    config = json.loads(config_path.read_text())
    if config.get("model_type") != "AMPLIFY":
        return None
    model = LegacyAmplify(SimpleNamespace(**config))
    load_model(model, str(path / "model.safetensors"), strict=True)
    return model


def load_legacy_tokenizer(model_id: str) -> Any:
    tokenizer_class = get_class_from_dynamic_module(
        "tokenizer.ProteinTokenizer", model_id
    )
    return tokenizer_class.from_pretrained(model_id)
