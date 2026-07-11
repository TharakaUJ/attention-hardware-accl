"""
train.py
========
Entry point. Wires together config, data, model, MobileCLIP backbone,
loss/similarity, optimizer/scheduler, and the training/validation loop.

Run:
    python train.py

Edit `Config` defaults in config.py, or construct a custom Config here,
to change any hyperparameter.
"""

import os
import time
from functools import partial

import torch
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from config import Config
from mobileclip_wrapper import MobileCLIPWrapper
from model import RefinementModel
from losses import build_similarity_and_loss
from dataset import (
    PromptRefinementDataset, collate_fn, make_splits,
    load_coco_classes, EmbeddingCache, get_or_compute_class_embeddings,
)
from attention import masked_mean_pool
from evaluator import compute_metrics
from utils import (
    set_seed, build_optimizer, build_scheduler,
    save_checkpoint, find_latest_checkpoint, load_checkpoint,
    CSVLogger, EarlyStopper,
)

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

# Forces PyTorch to share memory via files instead of file descriptors
torch.multiprocessing.set_sharing_strategy('file_system')



def encode_batch(mobileclip: MobileCLIPWrapper, token_ids: torch.Tensor,
                  cache: EmbeddingCache, cfg: Config):
    """
    Runs MobileCLIP on a batch of token ids, using the on-disk cache when
    the backbone is frozen (so embeddings are deterministic across epochs).
    """
    cached = cache.get(token_ids) if cfg.cache_token_embeddings and cfg.freeze_mobileclip else None
    if cached is not None:
        token_emb, mask = cached
        return token_emb.to(cfg.device), mask.to(cfg.device)

    token_emb, mask = mobileclip(token_ids)
    if cfg.cache_token_embeddings and cfg.freeze_mobileclip:
        cache.set(token_ids, (token_emb.detach(), mask.detach()))
    return token_emb, mask


def run_epoch(loader, mobileclip, model, similarity, loss_fn, class_emb,
              optimizer, scheduler, scaler, cache, cfg: Config,
              epoch: int, csv_logger: CSVLogger, tb_writer, train: bool):
    model.train(train)
    total_loss = 0.0
    num_batches = 0
    all_query_emb, all_labels = [], []

    phase = "train" if train else "val"
    pbar = tqdm(loader, desc=f"Epoch {epoch} [{phase}]")

    optimizer.zero_grad(set_to_none=True) if train else None

    for step, batch in enumerate(pbar):
        token_ids = batch["token_ids"].to(cfg.device)
        soft_labels = batch["soft_labels"].to(cfg.device)

        with torch.set_grad_enabled(train):
            with autocast(device_type="cuda" if cfg.device == "cuda" else "cpu",
                          enabled=cfg.mixed_precision and cfg.device == "cuda"):
                token_emb, mask = encode_batch(mobileclip, token_ids, cache, cfg)
                query_emb = model(token_emb, mask)
                loss = loss_fn(query_emb, class_emb, soft_labels)
                loss_to_backprop = loss / cfg.grad_accumulation_steps

        if train:
            scaler.scale(loss_to_backprop).backward()

            if (step + 1) % cfg.grad_accumulation_steps == 0:
                if cfg.grad_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()

        total_loss += loss.item()
        num_batches += 1
        pbar.set_postfix(loss=loss.item())

        if not train:
            all_query_emb.append(query_emb.detach())
            all_labels.append(soft_labels.detach())

        if train and cfg.use_tensorboard and tb_writer is not None and step % cfg.log_every_n_steps == 0:
            global_step = epoch * len(loader) + step
            tb_writer.add_scalar("train/loss_step", loss.item(), global_step)
            tb_writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)

    avg_loss = total_loss / max(1, num_batches)
    metrics = {"loss": avg_loss}

    if not train and len(all_query_emb) > 0:
        query_emb = torch.cat(all_query_emb, dim=0)
        labels = torch.cat(all_labels, dim=0)
        metrics.update(compute_metrics(query_emb, class_emb, labels, similarity, cfg))

    if csv_logger is not None:
        row = {"epoch": epoch, "phase": phase, **metrics}
        csv_logger.log(row)

    if cfg.use_tensorboard and tb_writer is not None:
        for k, v in metrics.items():
            tb_writer.add_scalar(f"{phase}/{k}", v, epoch)

    return metrics


def main(cfg: Config = None):
    cfg = cfg or Config()
    set_seed(cfg.random_seed)

    print(f"Using device: {cfg.device}")

    # ---------------------------------------------------------------
    # Backbone + data
    # ---------------------------------------------------------------
    mobileclip = MobileCLIPWrapper(
        model_name=cfg.mobileclip_model_name,
        pretrained_path=cfg.mobileclip_pretrained_path,
        freeze=cfg.freeze_mobileclip,
        device=cfg.device,
        cfg=cfg,
    )
    cfg.mobileclip_embed_dim = mobileclip.embed_dim

    class_list = load_coco_classes(cfg.coco_classes_path)

    full_dataset = PromptRefinementDataset(cfg, mobileclip.tokenize, class_list)
    train_set, val_set = make_splits(full_dataset, cfg)

    train_loader = DataLoader(
        train_set, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, collate_fn=collate_fn, drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, collate_fn=collate_fn,
    )

    cache = EmbeddingCache(cfg)
    class_emb = get_or_compute_class_embeddings(
        cfg, mobileclip, class_list, partial(masked_mean_pool)
    )

    # ---------------------------------------------------------------
    # Model, loss, optimizer
    # ---------------------------------------------------------------
    model = RefinementModel(cfg, mobileclip.embed_dim).to(cfg.device)
    similarity, loss_fn = build_similarity_and_loss(cfg)
    similarity.to(cfg.device)

    # Trainable parameters include the refinement model always, and
    # MobileCLIP's parameters only if explicitly unfrozen, plus the
    # learnable-temperature parameter if that similarity mode is chosen.
    trainable_params = list(model.parameters()) + list(similarity.parameters())
    if not cfg.freeze_mobileclip:
        trainable_params += list(mobileclip.parameters())

    optimizer = build_optimizer(cfg, trainable_params)
    scheduler = build_scheduler(cfg, optimizer, steps_per_epoch=len(train_loader))
    scaler = GradScaler(enabled=cfg.mixed_precision and cfg.device == "cuda")

    # ---------------------------------------------------------------
    # Resume
    # ---------------------------------------------------------------
    start_epoch = 0
    best_val_loss = float("inf")
    resume_path = cfg.resume_from or find_latest_checkpoint(cfg)
    if resume_path and os.path.exists(resume_path):
        print(f"Resuming from checkpoint: {resume_path}")
        state = load_checkpoint(resume_path, model, optimizer, scheduler, map_location=cfg.device)
        start_epoch = state["epoch"] + 1
        best_val_loss = state.get("best_val_metric", float("inf"))

    # ---------------------------------------------------------------
    # Logging
    # ---------------------------------------------------------------
    csv_logger = CSVLogger(os.path.join(cfg.log_dir, "metrics.csv")) if cfg.use_csv_log else None
    tb_writer = SummaryWriter(cfg.log_dir) if (cfg.use_tensorboard and SummaryWriter is not None) else None
    early_stopper = EarlyStopper(cfg.early_stopping_patience, cfg.early_stopping_min_delta, mode="min")

    # ---------------------------------------------------------------
    # Training loop
    # ---------------------------------------------------------------
    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()

        run_epoch(train_loader, mobileclip, model, similarity, loss_fn, class_emb,
                   optimizer, scheduler, scaler, cache, cfg, epoch, csv_logger, tb_writer,
                   train=True)

        val_metrics = {"loss": None}
        if epoch % cfg.validation_interval == 0:
            val_metrics = run_epoch(val_loader, mobileclip, model, similarity, loss_fn, class_emb,
                                     optimizer, scheduler, scaler, cache, cfg, epoch,
                                     csv_logger, tb_writer, train=False)
            print(f"Epoch {epoch} val metrics: {val_metrics}")

        if epoch % cfg.checkpoint_interval == 0:
            is_best = val_metrics["loss"] is not None and val_metrics["loss"] < best_val_loss
            if is_best:
                best_val_loss = val_metrics["loss"]
            save_checkpoint(cfg, epoch, model, optimizer, scheduler, best_val_loss)

        if val_metrics["loss"] is not None:
            should_stop = early_stopper.step(val_metrics["loss"])
            if should_stop:
                print(f"Early stopping at epoch {epoch} (no improvement for "
                      f"{cfg.early_stopping_patience} validations).")
                break

        print(f"Epoch {epoch} completed in {time.time() - t0:.1f}s")

    if tb_writer is not None:
        tb_writer.close()

    print("Training complete.")


if __name__ == "__main__":
    main()
