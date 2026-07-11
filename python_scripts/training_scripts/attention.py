"""
attention.py
============
Building blocks for the refinement network: positional embeddings, an
optional learned CLS token, and a configurable Transformer encoder stack
built from `nn.TransformerEncoderLayer` (so we get well-tested, fast
attention/FFN implementations for free) wrapped with the extra options
the spec asks for (pre/post-LN, activation choice, etc).
"""

from typing import Optional
import math
import torch
import torch.nn as nn

from config import ActivationType


def get_activation(name: ActivationType) -> nn.Module:
    return {
        "gelu": nn.GELU(),
        "relu": nn.ReLU(),
        "silu": nn.SiLU(),
    }[name]


class LearnedPositionalEmbedding(nn.Module):
    """Simple learned absolute positional embedding table."""

    def __init__(self, max_len: int, dim: int):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        return x + self.pos_embedding[:, :seq_len, :]


class CLSToken(nn.Module):
    """A learned token prepended to the sequence, analogous to BERT/ViT."""

    def __init__(self, dim: int):
        super().__init__()
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        b = x.shape[0]
        cls_tokens = self.cls.expand(b, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        # CLS token is always "attended to", so pad the mask with a 1.
        cls_mask = torch.ones(b, 1, dtype=mask.dtype, device=mask.device)
        mask = torch.cat([cls_mask, mask], dim=1)
        return x, mask


class TransformerRefinementStack(nn.Module):
    """
    A configurable stack of Transformer encoder layers used to refine
    token embeddings. Uses PyTorch's built-in `TransformerEncoderLayer`
    for correctness/performance, exposing the knobs the spec requires.
    """

    def __init__(
        self,
        hidden_dim: int,
        ffn_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        activation: ActivationType,
        norm_first: bool,
    ):
        super().__init__()
        act_fn = {"gelu": "gelu", "relu": "relu", "silu": "gelu"}.get(activation, "gelu")
        # nn.TransformerEncoderLayer only natively supports 'relu'/'gelu' as
        # string activations; for 'silu' we pass the module directly.
        activation_arg = get_activation(activation) if activation == "silu" else act_fn

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation=activation_arg,
            batch_first=True,
            norm_first=norm_first,  # True = Pre-LN, False = Post-LN
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None):
        # nn.TransformerEncoder expects key_padding_mask with True == PAD
        # (i.e. "ignore this position"), but our masks use 1 == real token.
        pad_mask = None
        if key_padding_mask is not None:
            pad_mask = key_padding_mask == 0
        return self.encoder(x, src_key_padding_mask=pad_mask)


def masked_mean_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token states over real (non-padding) tokens only."""
    mask = mask.unsqueeze(-1).type_as(x)  # [B, T, 1]
    summed = (x * mask).sum(dim=1)
    count = mask.sum(dim=1).clamp(min=1e-6)
    return summed / count


def last_token_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Take the hidden state at the last real (non-padding) token per row."""
    lengths = mask.sum(dim=1).clamp(min=1) - 1  # index of last real token
    batch_idx = torch.arange(x.shape[0], device=x.device)
    return x[batch_idx, lengths.long()]
