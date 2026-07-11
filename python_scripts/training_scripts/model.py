"""
model.py
========
The trainable refinement network:

    token embeddings -> [optional CLS + pos emb] -> Transformer stack
        -> pooling (cls / mean / last) -> [optional projection head]
        -> [optional residual: output = pooled_input + refinement]
        -> [optional L2 normalize]

Everything is gated by Config flags so architecture variants can be
explored without touching code.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from attention import (
    LearnedPositionalEmbedding,
    CLSToken,
    TransformerRefinementStack,
    masked_mean_pool,
    last_token_pool,
)


class RefinementModel(nn.Module):
    def __init__(self, cfg: Config, mobileclip_embed_dim: int):
        super().__init__()
        self.cfg = cfg

        # If MobileCLIP's embed dim differs from our chosen hidden_dim,
        # project into hidden_dim first. If they match, this is an
        # identity-equivalent linear layer that the model can still learn
        # to adjust, so we keep it simple and always include it.
        self.input_proj = nn.Linear(mobileclip_embed_dim, cfg.hidden_dim)

        self.use_cls = cfg.pooling == "cls" and cfg.use_learned_cls_token
        if self.use_cls:
            self.cls_token = CLSToken(cfg.hidden_dim)

        self.use_pos_emb = cfg.use_positional_embeddings
        if self.use_pos_emb:
            max_len = cfg.max_prompt_len + (1 if self.use_cls else 0)
            self.pos_emb = LearnedPositionalEmbedding(max_len, cfg.hidden_dim)

        self.transformer = TransformerRefinementStack(
            hidden_dim=cfg.hidden_dim,
            ffn_dim=cfg.ffn_dim,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
            activation=cfg.activation,
            norm_first=cfg.norm_first,
        )

        self.use_projection_head = cfg.use_projection_head
        if self.use_projection_head:
            self.projection_head = nn.Sequential(
                nn.Linear(cfg.hidden_dim, cfg.projection_dim),
                nn.GELU(),
                nn.Linear(cfg.projection_dim, cfg.output_dim),
            )
        else:
            # If dims don't match, we still need a projection to output_dim.
            if cfg.hidden_dim != cfg.output_dim:
                self.projection_head = nn.Linear(cfg.hidden_dim, cfg.output_dim)
                self.use_projection_head = True
            else:
                self.projection_head = nn.Identity()

        self.use_residual_refinement = cfg.use_residual_refinement
        self.normalize_output = cfg.normalize_output

    # -----------------------------------------------------------------
    def _pool(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.cfg.pooling == "cls":
            # First token is CLS (either learned-and-prepended, or we just
            # reuse position 0 of the sequence if no learned CLS is used).
            return x[:, 0, :]
        elif self.cfg.pooling == "mean":
            return masked_mean_pool(x, mask)
        elif self.cfg.pooling == "last":
            return last_token_pool(x, mask)
        else:
            raise ValueError(f"Unknown pooling strategy: {self.cfg.pooling}")

    def forward(self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_embeddings: [B, T, D_mobileclip] frozen (or unfrozen) MobileCLIP outputs
            attention_mask:   [B, T] 1 = real token, 0 = padding
        Returns:
            refined_embedding: [B, output_dim]
        """
        x = self.input_proj(token_embeddings)  # [B, T, hidden_dim]
        mask = attention_mask

        if self.use_cls:
            x, mask = self.cls_token(x, mask)

        if self.use_pos_emb:
            x = self.pos_emb(x)

        refined_tokens = self.transformer(x, key_padding_mask=mask)

        # Pool BEFORE and if requested also compute a residual against the
        # *pooled input* (not the raw token sequence), since "input" for a
        # sentence-level embedding is naturally the pooled representation.
        pooled_input = self._pool(x, mask)
        pooled_refined = self._pool(refined_tokens, mask)

        if self.use_residual_refinement and self.cfg.use_residual:
            combined = pooled_input + pooled_refined
        else:
            combined = pooled_refined

        out = self.projection_head(combined)

        if self.normalize_output:
            out = F.normalize(out, p=2, dim=-1)

        return out
