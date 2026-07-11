"""
inference.py
============
Load a trained checkpoint (e.g. checkpoints/latest.pt) and use it to rank
COCO classes for one or more prompts.

Usage
-----
    python inference.py --checkpoint checkpoints/latest.pt --prompt "something to drink water from"

    python inference.py --checkpoint checkpoints/latest.pt \
        --prompt "a fast vehicle" "something to sit on" --top_k 5

    # Interactive mode (no --prompt given):
    python inference.py --checkpoint checkpoints/latest.pt
"""

import argparse
from typing import List

import torch

from config import Config
from mobileclip_wrapper import MobileCLIPWrapper
from model import RefinementModel
from losses import build_similarity_and_loss
from dataset import load_coco_classes, get_or_compute_class_embeddings
from attention import masked_mean_pool
from functools import partial


def load_model_for_inference(checkpoint_path: str, device: str = None):
    """
    Rebuilds Config, MobileCLIP wrapper, RefinementModel and the class
    embedding table from a saved checkpoint, and puts everything in eval
    mode. Returns a dict with everything `predict()` needs.
    """
    raw = torch.load(checkpoint_path, map_location="cpu")

    # The checkpoint stores the exact Config used for training (as a plain
    # dict), so we rebuild an identical Config rather than relying on
    # whatever config.py's current defaults happen to be.
    cfg_dict = raw["config"]
    cfg = Config(**cfg_dict)
    if device is not None:
        cfg.device = device

    mobileclip = MobileCLIPWrapper(
        model_name=cfg.mobileclip_model_name,
        pretrained_path=cfg.mobileclip_pretrained_path,
        freeze=True,          # always freeze for inference
        device=cfg.device,
        cfg=cfg
    )
    mobileclip.eval()

    model = RefinementModel(cfg, mobileclip.embed_dim).to(cfg.device)
    model.load_state_dict(raw["model_state"])
    model.eval()

    similarity, _ = build_similarity_and_loss(cfg)
    similarity.to(cfg.device)
    similarity.eval()

    class_list = load_coco_classes(cfg.coco_classes_path)
    class_emb = get_or_compute_class_embeddings(
        cfg, mobileclip, class_list, partial(masked_mean_pool)
    )

    print(f"Loaded checkpoint from epoch {raw.get('epoch')} "
          f"(best_val_metric={raw.get('best_val_metric')})")

    return {
        "cfg": cfg,
        "mobileclip": mobileclip,
        "model": model,
        "similarity": similarity,
        "class_list": class_list,
        "class_emb": class_emb,
    }


@torch.no_grad()
def predict(bundle: dict, prompts: List[str], top_k: int = 5):
    """
    Runs a batch of prompts through the trained pipeline and returns, for
    each prompt, the top_k (class, score) pairs sorted by similarity.
    """
    cfg = bundle["cfg"]
    mobileclip = bundle["mobileclip"]
    model = bundle["model"]
    similarity = bundle["similarity"]
    class_list = bundle["class_list"]
    class_emb = bundle["class_emb"]

    token_ids = mobileclip.tokenize(prompts)
    token_emb, mask = mobileclip(token_ids)
    query_emb = model(token_emb, mask)                  # [B, D]
    sims = similarity(query_emb, class_emb)              # [B, C]

    results = []
    top_vals, top_idx = sims.topk(k=min(top_k, len(class_list)), dim=-1)
    for row_vals, row_idx in zip(top_vals.tolist(), top_idx.tolist()):
        results.append([(class_list[i], v) for i, v in zip(row_idx, row_vals)])
    return results


def print_results(prompts: List[str], results):
    for prompt, ranked in zip(prompts, results):
        print(f"\nPrompt: {prompt!r}")
        for rank, (cls, score) in enumerate(ranked, start=1):
            print(f"  {rank}. {cls:<20s} score={score:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Test a trained refinement model.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/latest.pt",
                         help="Path to a checkpoint saved by train.py (e.g. checkpoints/latest.pt)")
    parser.add_argument("--prompt", type=str, nargs="+", default=None,
                         help="One or more prompts to test. If omitted, drops into interactive mode.")
    parser.add_argument("--top_k", type=int, default=5,
                         help="Number of top classes to show per prompt.")
    parser.add_argument("--device", type=str, default=None,
                         help="Override device, e.g. 'cpu' or 'cuda'. Defaults to what training used.")
    args = parser.parse_args()

    bundle = load_model_for_inference(args.checkpoint, device=args.device)

    if args.prompt:
        results = predict(bundle, args.prompt, top_k=args.top_k)
        print_results(args.prompt, results)
        return

    # Interactive mode
    print("\nInteractive mode — type a prompt and press Enter (Ctrl+C or 'quit' to exit).")
    while True:
        try:
            prompt = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt or prompt.lower() in ("quit", "exit"):
            break
        results = predict(bundle, [prompt], top_k=args.top_k)
        print_results([prompt], results)


if __name__ == "__main__":
    main()
