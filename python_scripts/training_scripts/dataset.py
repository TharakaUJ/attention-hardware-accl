"""
dataset.py
==========
Loads `training_data.json` + `coco_classes.txt`, builds a dense soft-label
matrix [num_prompts, num_classes], tokenizes prompts, and (optionally)
caches MobileCLIP token embeddings to disk so repeated epochs/runs don't
recompute frozen-backbone forward passes.

The exact JSON field names are expected to vary slightly across data
generation runs, so `_extract_prompt` / `_extract_matches` are the only
places that need editing if your schema differs.
"""

import json
import os
import hashlib
from typing import List, Dict, Tuple

import torch
from torch.utils.data import Dataset, random_split

from config import Config


def _extract_prompt(record: dict) -> str:
    """Adjust here if your JSON uses a different key for the prompt text."""
    for key in ("prompt", "text", "query", "caption"):
        if key in record:
            # print(f"Extracted prompt: {record[key]}")
            # print("======================================")
            return record[key]
    raise KeyError(f"Could not find a prompt field in record: {record}")


def _extract_matches(record: dict) -> List[Tuple[str, float]]:
    """Adjust here if your JSON uses different match/score field names."""
    matches_key = "scores"
    matches = record[matches_key]
    out = []
    for m in matches.keys():
        cls = m
        score = matches[m]
        out.append((cls, float(score)))
    # print(f"Extracted labels: {out}")
    # print("======================================")
    return out


def load_coco_classes(path: str) -> List[str]:
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def load_training_records(path: str) -> List[dict]:
    with open(path, "r") as f:
        return json.load(f)


class PromptRefinementDataset(Dataset):
    """
    Each item is:
        {
            "prompt": str,
            "token_ids": LongTensor [T],
            "soft_labels": FloatTensor [num_classes],
        }

    Token embeddings themselves are NOT computed here (that happens in the
    training loop / a collate step using the MobileCLIP wrapper), because
    embedding computation may need to run on GPU in batches for efficiency.
    We do, however, support caching *token ids* trivially (they're cheap)
    and optionally caching full embeddings via `EmbeddingCache` below.
    """

    def __init__(self, cfg: Config, tokenizer_fn, class_list: List[str]):
        self.cfg = cfg
        self.class_list = class_list
        self.class_to_idx = {c: i for i, c in enumerate(class_list)}

        records = load_training_records(cfg.training_data_path)
        self.prompts = []
        self.soft_labels = []

        for rec in records:
            prompt = _extract_prompt(rec)
            matches = _extract_matches(rec)
            label_vec = torch.zeros(len(class_list), dtype=torch.float32)
            for cls, score in matches:
                if cls in self.class_to_idx:
                    label_vec[self.class_to_idx[cls]] = score
                else:
                    raise ValueError(f"Unknown class {cls} in record: {rec}")
            self.prompts.append(prompt)
            self.soft_labels.append(label_vec)

        # Tokenize once up front — cheap relative to embedding computation,
        # and lets the DataLoader collate function stay simple.
        self.token_ids = tokenizer_fn(self.prompts)  # [N, T]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {
            "prompt": self.prompts[idx],
            "token_ids": self.token_ids[idx],
            "soft_labels": self.soft_labels[idx],
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    token_ids = torch.stack([b["token_ids"] for b in batch])
    soft_labels = torch.stack([b["soft_labels"] for b in batch])
    prompts = [b["prompt"] for b in batch]
    return {"token_ids": token_ids, "soft_labels": soft_labels, "prompts": prompts}


def make_splits(dataset: Dataset, cfg: Config):
    """Deterministic train/val split using a fixed generator seed."""
    val_size = int(len(dataset) * cfg.val_split)
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(cfg.random_seed)
    return random_split(dataset, [train_size, val_size], generator=generator)


# ---------------------------------------------------------------------
# Embedding cache
# ---------------------------------------------------------------------
class EmbeddingCache:
    """
    Very small disk cache keyed by a hash of (model_name, token_ids), so
    that re-running training with the same frozen MobileCLIP and the same
    data doesn't recompute token embeddings every epoch. Only useful when
    MobileCLIP is frozen (cfg.freeze_mobileclip=True) and
    cfg.cache_token_embeddings=True — with an unfrozen backbone the
    embeddings are not constant across epochs, so caching is skipped.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dir = os.path.join(cfg.cache_dir, "token_embeddings")
        os.makedirs(self.dir, exist_ok=True)

    def _key(self, token_ids: torch.Tensor) -> str:
        h = hashlib.sha1(token_ids.cpu().numpy().tobytes()).hexdigest()
        return os.path.join(self.dir, f"{self.cfg.mobileclip_model_name}_{h}.pt")

    def get(self, token_ids: torch.Tensor):
        path = self._key(token_ids)
        if os.path.exists(path):
            return torch.load(path, map_location="cpu")
        return None

    def set(self, token_ids: torch.Tensor, embeddings_tuple: tuple):
        if not self.cfg.cache_token_embeddings or not self.cfg.freeze_mobileclip:
            return
        path = self._key(token_ids)
        
        # Move both tensors inside the tuple to the CPU
        embeddings_cpu = tuple(t.cpu() for t in embeddings_tuple)
        
        # Save the processed tuple
        torch.save(embeddings_cpu, path)



def get_or_compute_class_embeddings(cfg: Config, mobileclip, class_list: List[str],
                                     pool_fn) -> torch.Tensor:
    """
    Computes (and optionally caches) a single pooled embedding per COCO
    class, using the *raw* MobileCLIP output (not the trainable refinement
    network) as the fixed target space we align prompts to. Computed once
    since these never change during training.
    """
    cache_path = os.path.join(cfg.cache_dir, f"class_embeddings_{cfg.mobileclip_model_name}.pt")
    if cfg.cache_class_embeddings and os.path.exists(cache_path):
        return torch.load(cache_path, map_location=cfg.device)

    with torch.no_grad():
        token_ids = mobileclip.tokenize(class_list)
        token_emb, mask = mobileclip(token_ids)
        class_embeddings = pool_fn(token_emb, mask)  # [C, D]

    if cfg.cache_class_embeddings:
        torch.save(class_embeddings.cpu(), cache_path)

    return class_embeddings.to(cfg.device)


if __name__ == "__main__":
    # Quick sanity check that the dataset loads and splits correctly.
    cfg = Config()
    from mobileclip_wrapper import MobileCLIPWrapper
    mobileclip = MobileCLIPWrapper(
        model_name=cfg.mobileclip_model_name,
        pretrained_path=cfg.mobileclip_pretrained_path,
        freeze=True,
        device=cfg.device,
        cfg=cfg
    )
    class_list = load_coco_classes(cfg.coco_classes_path)
    dataset = PromptRefinementDataset(cfg, mobileclip.tokenize, class_list)
    train_set, val_set = make_splits(dataset, cfg)
    print(f"Loaded {len(dataset)} records; train={len(train_set)}, val={len(val_set)}")