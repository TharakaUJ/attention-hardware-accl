"""
mobileclip_wrapper.py
======================
Thin wrapper around the official MobileCLIP implementation.

Why a wrapper at all?
---------------------
1. We need *token-level* embeddings (not just the pooled sentence embedding)
   because our refinement network is a small Transformer that attends over
   the token sequence. MobileCLIP's public API usually only exposes the
   final pooled text embedding, so we hook into the text encoder to grab
   the pre-pooling token states.
2. We want a single place to toggle "frozen vs trainable" so the rest of
   the codebase never has to think about it.
3. Isolating the (somewhat fragile, version-dependent) MobileCLIP import
   here means the rest of the project only depends on this module's clean
   interface, not on MobileCLIP internals.

Requirements
------------
This module expects the official `mobileclip` package to be importable,
e.g. installed from https://github.com/apple/ml-mobileclip

    pip install git+https://github.com/apple/ml-mobileclip.git

If it isn't available, a clear error is raised with installation
instructions rather than failing with a cryptic ImportError deep in
someone else's stack trace.
"""

from pyexpat import model
from typing import List, Tuple
import torch
import torch.nn as nn
from config import Config



class MobileCLIPWrapper(nn.Module):
    """
    Exposes:
        tokenize(prompts: List[str]) -> LongTensor [B, T]
        forward(token_ids) -> (token_embeddings [B, T, D], attention_mask [B, T])
        embed_dim: int

    The wrapper freezes the underlying model by default. Call
    `set_trainable(True)` to unfreeze it later (e.g. for fine-tuning
    experiments), as required by the spec.
    """

    def __init__(self,cfg:Config, model_name: str = "mobileclip_s0",
                 pretrained_path: str = None,
                 freeze: bool = True,
                 device: str = "cpu"):
        super().__init__()
        self.cfg = cfg
        self.model_name = model_name
        self.device = device

        try:
            import mobileclip
        except ImportError as e:
            raise ImportError(
                "The 'mobileclip' package is required. Install it with:\n"
                "  pip install git+https://github.com/apple/ml-mobileclip.git\n"
                "and download the desired checkpoint per their instructions."
            ) from e

        # `create_model_and_transforms` returns (model, _, preprocess) in the
        # official repo; we only need the model + its tokenizer.
        self.model, _, _ = mobileclip.create_model_and_transforms(
            model_name, pretrained=pretrained_path
        )
        self.tokenizer = mobileclip.get_tokenizer(model_name)

        self.model.to(device)

        # Discover the text encoder's hidden dim from its token embedding
        # table. Different MobileCLIP variants expose this slightly
        # differently, so we try a couple of common attribute paths.
        text_encoder = self._get_text_encoder()
        self.embed_dim = self._infer_embed_dim(text_encoder)

        self.set_trainable(not freeze)

    # -----------------------------------------------------------------
    def _get_text_encoder(self):
        # Most CLIP-style models expose `.transformer` or `.text_encoder`
        for attr in ("text_encoder", "transformer"):
            if hasattr(self.model, attr):
                return getattr(self.model, attr)
        return self.model  # fall back: assume model itself is the text tower

    def _infer_embed_dim(self, text_encoder) -> int:
        if hasattr(self.model, "token_embedding"):
            return self.model.token_embedding.embedding_dim
        if hasattr(text_encoder, "width"):
            return text_encoder.width
        # Last resort: run a dummy forward pass.
        with torch.no_grad():
            dummy = self.tokenize(["a photo"])
            emb, _ = self.forward(dummy)
        return emb.shape[-1]

    # -----------------------------------------------------------------
    def set_trainable(self, trainable: bool):
        """Toggle whether MobileCLIP's parameters receive gradients."""
        for p in self.model.parameters():
            p.requires_grad = trainable
        self.model.train(trainable)

    # -----------------------------------------------------------------
    def tokenize(self, prompts: List[str]) -> torch.Tensor:
        """Tokenize a batch of strings into a padded LongTensor [B, T]."""
        tokens = self.tokenizer(prompts, max_length=self.cfg.max_prompt_len, padding="max_length", truncation=True)
        return tokens.to(self.device)

    # -----------------------------------------------------------------
    def forward(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            token_embeddings: [B, T, D] pre-pooling token states
            attention_mask:   [B, T]    1 for real tokens, 0 for padding
        """
        attention_mask = (token_ids != 0).long()

        # Grad context depends on whether MobileCLIP is frozen. We always
        # run the forward under `torch.set_grad_enabled` matching the
        # current requires_grad state so that:
        #   - frozen mode:  no graph is built for MobileCLIP (saves memory)
        #   - unfrozen mode: gradients flow normally.
        grad_enabled = any(p.requires_grad for p in self.model.parameters())
        with torch.set_grad_enabled(grad_enabled):
            token_embeddings = self._encode_tokens(token_ids)

        return token_embeddings, attention_mask

    def _encode_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Runs MobileCLIP's text tower up to (but not including) the final
        pooling + projection step, returning per-token hidden states.

        NOTE: The exact internal call sequence is version-dependent. This
        implementation follows the standard OpenCLIP-style text tower
        (token_embedding -> + positional_embedding -> transformer ->
        ln_final), which MobileCLIP's text encoder is based on. If your
        installed version differs, adjust this method only — the rest of
        the codebase is unaffected.
        """
        model = self.model
        x = model.text_encoder.embedding_layer(token_ids)  # [B, T, D]
        if hasattr(model, "positional_embedding"):
            x = x + model.positional_embedding[: x.shape[1]]
        if hasattr(model, "transformer"):
            x = x.permute(1, 0, 2) if getattr(model, "transformer_takes_seq_first", False) else x
            x = model.transformer(x)
            x = x.permute(1, 0, 2) if getattr(model, "transformer_takes_seq_first", False) else x
        if hasattr(model, "ln_final"):
            x = model.ln_final(x)
        return x
