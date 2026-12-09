"""Shared multilingual E5 encoder with portable PyTorch parameters."""

import torch
from torch import nn
from torch.nn import functional as F

from .resources import load_weights


class EncoderLayer(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width, eps=1e-12)
        self.up = nn.Linear(width, intermediate)
        self.down = nn.Linear(intermediate, width)
        self.norm2 = nn.LayerNorm(width, eps=1e-12)

    def forward(self, hidden, mask):
        batch, length, width = hidden.shape
        query, key, value = (
            self.qkv(hidden)
            .reshape(batch, length, 3, 12, width // 12)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        context = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        attended = self.norm1(
            hidden + self.proj(context.transpose(1, 2).reshape(batch, length, width))
        )
        return self.norm2(attended + self.down(F.gelu(self.up(attended))))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        state = load_weights("encoder")
        vocabulary, width = state["word.weight"].shape
        intermediate = state["layers.0.up.bias"].numel()
        depth = sum(key.endswith(".qkv.weight") for key in state)
        with torch.device("meta"):
            self.word = nn.Embedding(vocabulary, width)
            self.register_buffer("pos", torch.empty(state["pos"].shape))
            self.register_buffer("type0", torch.empty(width))
            self.norm = nn.LayerNorm(width, eps=1e-12)
            self.layers = nn.ModuleList(
                EncoderLayer(width, intermediate) for _ in range(depth)
            )
        self.load_state_dict(state, strict=True, assign=True)
        self.requires_grad_(False)

    def forward(self, token_ids):
        hidden = self.norm(
            self.word(token_ids) + self.type0 + self.pos[: token_ids.size(1)]
        )
        mask = (token_ids != 1)[:, None, None, :]
        for layer in self.layers:
            hidden = layer(hidden, mask)
        return hidden
