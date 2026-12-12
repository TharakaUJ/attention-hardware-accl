"""
evaluator.py
============
Retrieval-style evaluation metrics for the refinement model.

For each prompt, we rank all COCO classes by similarity to the refined
embedding and compare against the soft-label ground truth. Since ground
truth is soft (multiple plausible classes per prompt), we treat any class
with soft_label >= cfg.soft_label_threshold as a "correct" retrieval
target for Top-K / Recall@K purposes, and the single argmax class as the
target for MRR.
"""

from typing import Dict, List
import torch

from config import Config


@torch.no_grad()
def compute_metrics(query_emb: torch.Tensor, class_emb: torch.Tensor,
                     soft_labels: torch.Tensor, similarity_fn,
                     cfg: Config) -> Dict[str, float]:
    """
    Args:
        query_emb:   [N, D] refined embeddings for the whole eval set
        class_emb:   [C, D] COCO class embeddings
        soft_labels: [N, C] ground-truth relevance scores
        similarity_fn: callable(query, keys) -> [N, C] similarity matrix
    Returns:
        dict of metric_name -> float
    """
    sims = similarity_fn(query_emb, class_emb)  # [N, C]
    N, C = sims.shape

    ranked_idx = sims.argsort(dim=-1, descending=True)  # [N, C]
    positive_mask = soft_labels >= cfg.soft_label_threshold  # [N, C] bool
    top1_target = soft_labels.argmax(dim=-1)  # [N]

    metrics = {}

    # --- Top-K accuracy: is the single best (argmax) target class within
    #     the model's top-K predictions? --------------------------------
    for k in cfg.eval_top_k:
        topk = ranked_idx[:, :k]  # [N, k]
        hit = (topk == top1_target.unsqueeze(1)).any(dim=1)
        metrics[f"top{k}_accuracy"] = hit.float().mean().item()

    # --- Recall@K: of all classes considered "positive" for a prompt,
    #     what fraction appear in the top-K predictions? ------------------
    for k in cfg.recall_k:
        topk = ranked_idx[:, :k]  # [N, k]
        topk_hits = torch.zeros(N, C, dtype=torch.bool, device=sims.device)
        topk_hits.scatter_(1, topk, True)
        num_pos = positive_mask.sum(dim=1).clamp(min=1)
        recalled = (topk_hits & positive_mask).sum(dim=1).float()
        metrics[f"recall@{k}"] = (recalled / num_pos).mean().item()

    # --- Mean Reciprocal Rank of the top-1 (argmax) target -----------
    rank_of_target = (ranked_idx == top1_target.unsqueeze(1)).float().argmax(dim=1) + 1
    mrr = (1.0 / rank_of_target.float()).mean().item()
    metrics["mrr"] = mrr

    # --- Average cosine similarity to positive classes -----------------
    q_norm = torch.nn.functional.normalize(query_emb, p=2, dim=-1)
    c_norm = torch.nn.functional.normalize(class_emb, p=2, dim=-1)
    cos_sims = q_norm @ c_norm.T  # [N, C], always plain cosine regardless of similarity_fn
    masked_cos = cos_sims * positive_mask.float()
    num_pos = positive_mask.sum(dim=1).clamp(min=1)
    avg_pos_cos_sim = (masked_cos.sum(dim=1) / num_pos).mean().item()
    metrics["avg_cosine_sim_to_positives"] = avg_pos_cos_sim

    return metrics
