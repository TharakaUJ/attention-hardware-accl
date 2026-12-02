"""
Tiny single-head Vision Transformer for 28x28 grayscale images (MNIST / Fashion-MNIST).

    image (1x28x28) -> 16 patches of 7x7 -> Linear(49 -> D) + pos emb
        -> LayerNorm -> SingleHeadAttention -> residual      <- implemented in hardware
        -> LayerNorm -> MLP -> residual
        -> LayerNorm -> mean pool -> Linear(D -> 10)

The attention block is written out explicitly (no nn.MultiheadAttention) so it maps
one-to-one onto the hardware: Q/K/V projections without bias, no output projection.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleHeadAttention(nn.Module):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V, with Q = X Wq, K = X Wk, V = X Wv."""

    def __init__(self, dim: int):
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.scale = 1.0 / math.sqrt(dim)

    def forward(self, x: torch.Tensor, return_all: bool = False):
        q, k, v = self.q(x), self.k(x), self.v(x)          # [B, N, D]
        scores = q @ k.transpose(-2, -1) * self.scale     # [B, N, N]
        attn = scores.softmax(dim=-1)
        out = attn @ v                                    # [B, N, D]
        if return_all:
            return out, {"q": q, "k": k, "v": v, "scores": scores, "attn": attn}
        return out


class TinyViT(nn.Module):
    def __init__(self, dim: int = 64, patch: int = 7, img: int = 28, mlp_ratio: int = 2,
                 num_classes: int = 10):
        super().__init__()
        assert img % patch == 0
        self.patch = patch
        self.num_tokens = (img // patch) ** 2
        self.embed = nn.Linear(patch * patch, dim)
        self.pos = nn.Parameter(torch.randn(1, self.num_tokens, dim) * 0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SingleHeadAttention(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
                                 nn.Linear(dim * mlp_ratio, dim))
        self.norm_out = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def patchify(self, img: torch.Tensor) -> torch.Tensor:
        # [B, 1, 28, 28] -> [B, 16, 49], patches in row-major order
        p = F.unfold(img, kernel_size=self.patch, stride=self.patch)  # [B, 49, 16]
        return p.transpose(1, 2)

    def attention_input(self, img: torch.Tensor) -> torch.Tensor:
        """The token matrix X fed to the attention block (what the hardware receives)."""
        return self.norm1(self.embed(self.patchify(img)) + self.pos)

    def forward(self, img: torch.Tensor, return_attn: bool = False):
        x = self.embed(self.patchify(img)) + self.pos
        a, inter = self.attn(self.norm1(x), return_all=True)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        logits = self.head(self.norm_out(x).mean(dim=1))
        if return_attn:
            return logits, inter["attn"]
        return logits
