"""
losses.py
=========
Configurable similarity functions and loss functions.

All losses operate on:
    query_emb:   [B, D]     refined prompt embeddings (already normalized
                             if the model config asks for normalization)
    class_emb:   [C, D]     COCO class embeddings (precomputed, frozen)
    soft_labels: [B, C]     relevance scores in [0, 1], 0 for unmentioned
                             classes (dense target distribution)

Having every loss consume the same (query, class_emb, soft_labels) triple
keeps the training loop agnostic to which loss is selected.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# ---------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------
class Similarity(nn.Module):
    """Wraps the four supported similarity functions behind one interface."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.kind = cfg.similarity_type
        self.fixed_temperature = cfg.temperature
        if self.kind == "learnable_temp":
            # Store log(temperature) for numerical stability & to keep temp > 0.
            init = cfg.learnable_temperature_init
            self.log_temp = nn.Parameter(torch.log(torch.tensor(init)))

    def forward(self, query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """
        query: [B, D], keys: [C, D] -> returns [B, C] similarity matrix.
        """
        if self.kind == "dot":
            return query @ keys.T

        q = F.normalize(query, p=2, dim=-1)
        k = F.normalize(keys, p=2, dim=-1)
        sim = q @ k.T

        if self.kind == "cosine":
            return sim
        elif self.kind == "temp_cosine":
            return sim / self.fixed_temperature
        elif self.kind == "learnable_temp":
            temp = self.log_temp.exp().clamp(min=1e-3)
            return sim / temp
        else:
            raise ValueError(f"Unknown similarity type: {self.kind}")


# ---------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------
class RefinementLoss(nn.Module):
    """Dispatches to the loss selected in the config."""

    def __init__(self, cfg: Config, similarity: Similarity):
        super().__init__()
        self.cfg = cfg
        self.similarity = similarity

    def forward(self, query: torch.Tensor, class_emb: torch.Tensor,
                soft_labels: torch.Tensor) -> torch.Tensor:
        loss_type = self.cfg.loss_type
        fn = getattr(self, f"_{loss_type}")
        return fn(query, class_emb, soft_labels)

    # -- individual implementations -----------------------------------
    def _cosine_embedding(self, query, class_emb, soft_labels):
        """
        Cosine embedding loss between each query and its single best
        (argmax score) positive class. Simple and interpretable, though
        it discards the soft-label structure beyond the top match.
        """
        pos_idx = soft_labels.argmax(dim=-1)
        pos_emb = class_emb[pos_idx]  # [B, D]
        target = torch.ones(query.shape[0], device=query.device)
        return F.cosine_embedding_loss(query, pos_emb, target)

    def _mse(self, query, class_emb, soft_labels):
        """
        MSE between the query and a soft-label-weighted average of class
        embeddings ("soft target embedding"), both L2-normalized.
        """
        weights = soft_labels / soft_labels.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        target = weights @ class_emb  # [B, D] convex combination
        target = F.normalize(target, p=2, dim=-1)
        query_n = F.normalize(query, p=2, dim=-1)
        return F.mse_loss(query_n, target)

    def _kl_div(self, query, class_emb, soft_labels):
        """
        Treat similarity(query, all_classes) and the soft labels as two
        distributions over classes, minimizing their KL divergence. This
        is the most natural fit for "soft relevance scores" supervision,
        since it directly supervises the whole similarity vector rather
        than a single positive.
        """
        logits = self.similarity(query, class_emb)          # [B, C]
        log_p = F.log_softmax(logits, dim=-1)
        target_dist = soft_labels / soft_labels.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        # KLDivLoss expects log-probabilities as input, probabilities as target.
        return F.kl_div(log_p, target_dist, reduction="batchmean")

    def _infonce(self, query, class_emb, soft_labels):
        """
        Standard InfoNCE / cross-entropy over class logits, using the
        single highest-scoring class per prompt as the positive.
        """
        logits = self.similarity(query, class_emb)  # [B, C]
        pos_idx = soft_labels.argmax(dim=-1)
        return F.cross_entropy(logits, pos_idx)

    def _multiple_negatives_ranking(self, query, class_emb, soft_labels):
        """
        Multiple Negative Ranking Loss (a.k.a. in-batch softmax loss):
        for each query, its positive class competes against a sampled set
        of negative classes (classes with low/no relevance), encouraging
        higher similarity to positives relative to negatives.
        """
        cfg = self.cfg
        B, C = soft_labels.shape
        pos_idx = soft_labels.argmax(dim=-1)  # [B]

        losses = []
        for i in range(B):
            pos = pos_idx[i].item()
            # Sample negatives: any class below the positive threshold.
            neg_pool = (soft_labels[i] < cfg.soft_label_threshold).nonzero(as_tuple=True)[0]
            neg_pool = neg_pool[neg_pool != pos]
            if len(neg_pool) == 0:
                # Degenerate case: fall back to all classes but the positive.
                neg_pool = torch.tensor(
                    [j for j in range(C) if j != pos], device=query.device
                )
            k = min(cfg.num_negatives, len(neg_pool))
            neg_idx = neg_pool[torch.randperm(len(neg_pool))[:k]]

            candidate_idx = torch.cat([pos_idx[i:i + 1], neg_idx])
            candidates = class_emb[candidate_idx]  # [1+k, D]
            logits = self.similarity(query[i:i + 1], candidates).squeeze(0)  # [1+k]
            target = torch.tensor(0, device=query.device)  # positive is index 0
            losses.append(F.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0)))

        return torch.stack(losses).mean()

    def _triplet(self, query, class_emb, soft_labels):
        """
        Triplet margin loss: pull query toward its top positive class,
        push away from a sampled negative class, with a fixed margin.
        """
        cfg = self.cfg
        pos_idx = soft_labels.argmax(dim=-1)
        pos_emb = class_emb[pos_idx]

        neg_idx = self._sample_negative_indices(soft_labels)
        neg_emb = class_emb[neg_idx]

        return F.triplet_margin_loss(query, pos_emb, neg_emb, margin=cfg.triplet_margin)

    def _contrastive(self, query, class_emb, soft_labels):
        """
        Pairwise contrastive loss (Hadsell et al. style): positive pairs
        are pulled to similarity 1, negative pairs pushed below a margin.
        Uses cosine distance (1 - cos_sim) as the underlying distance.
        """
        cfg = self.cfg
        pos_idx = soft_labels.argmax(dim=-1)
        neg_idx = self._sample_negative_indices(soft_labels)

        pos_emb = class_emb[pos_idx]
        neg_emb = class_emb[neg_idx]

        q = F.normalize(query, p=2, dim=-1)
        pos_dist = 1 - F.cosine_similarity(q, F.normalize(pos_emb, p=2, dim=-1))
        neg_dist = 1 - F.cosine_similarity(q, F.normalize(neg_emb, p=2, dim=-1))

        pos_loss = pos_dist.pow(2)
        neg_loss = F.relu(cfg.contrastive_margin - neg_dist).pow(2)
        return (pos_loss + neg_loss).mean()

    # -- helpers --------------------------------------------------------
    def _sample_negative_indices(self, soft_labels: torch.Tensor) -> torch.Tensor:
        """Pick one low-relevance class index per row as a negative sample."""
        cfg = self.cfg
        B, C = soft_labels.shape
        neg_idx = torch.empty(B, dtype=torch.long, device=soft_labels.device)
        for i in range(B):
            pos = soft_labels[i].argmax().item()
            pool = (soft_labels[i] < cfg.soft_label_threshold).nonzero(as_tuple=True)[0]
            pool = pool[pool != pos]
            if len(pool) == 0:
                pool = torch.tensor([j for j in range(C) if j != pos], device=soft_labels.device)
            neg_idx[i] = pool[torch.randint(len(pool), (1,))]
        return neg_idx


def build_similarity_and_loss(cfg: Config):
    similarity = Similarity(cfg)
    loss_fn = RefinementLoss(cfg, similarity)
    return similarity, loss_fn
