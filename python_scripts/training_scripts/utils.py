"""
utils.py
========
Grab-bag of infrastructure helpers: reproducibility, optimizer/scheduler
factories, checkpoint save/load with auto-resume, and lightweight CSV
logging (TensorBoard logging is set up directly in train.py since it
needs a live SummaryWriter object threaded through the loop).
"""

import os
import glob
import random
import csv
from typing import Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import Config


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# Optimizer / scheduler factories
# ---------------------------------------------------------------------
def build_optimizer(cfg: Config, parameters) -> optim.Optimizer:
    params = [p for p in parameters if p.requires_grad]
    if cfg.optimizer == "adamw":
        return optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == "adam":
        return optim.Adam(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == "sgd":
        return optim.SGD(params, lr=cfg.learning_rate, momentum=cfg.momentum,
                          weight_decay=cfg.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {cfg.optimizer}")


def build_scheduler(cfg: Config, optimizer: optim.Optimizer, steps_per_epoch: int):
    total_steps = max(1, steps_per_epoch * cfg.epochs)

    if cfg.scheduler == "none":
        return None

    def warmup_lambda(step):
        if step < cfg.warmup_steps:
            return step / max(1, cfg.warmup_steps)
        return 1.0

    if cfg.scheduler == "cosine":
        warmup = optim.lr_scheduler.LambdaLR(optimizer, warmup_lambda)
        cosine = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_steps - cfg.warmup_steps)
        )
        return optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[cfg.warmup_steps]
        )
    elif cfg.scheduler == "linear":
        warmup = optim.lr_scheduler.LambdaLR(optimizer, warmup_lambda)
        linear = optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=0.0,
            total_iters=max(1, total_steps - cfg.warmup_steps),
        )
        return optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, linear], milestones=[cfg.warmup_steps]
        )
    elif cfg.scheduler == "step":
        return optim.lr_scheduler.StepLR(optimizer, step_size=max(1, cfg.epochs // 3), gamma=0.1)
    else:
        raise ValueError(f"Unknown scheduler: {cfg.scheduler}")


# ---------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------
def save_checkpoint(cfg: Config, epoch: int, model: nn.Module, optimizer, scheduler,
                     best_val_metric: float, extra: Optional[Dict[str, Any]] = None):
    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "best_val_metric": best_val_metric,
        "config": cfg.__dict__,
    }
    if extra:
        state.update(extra)
    path = os.path.join(cfg.checkpoint_dir, f"checkpoint_epoch{epoch:04d}.pt")
    torch.save(state, path)
    # Also keep a stable "latest" pointer for easy auto-resume.
    latest_path = os.path.join(cfg.checkpoint_dir, "latest.pt")
    torch.save(state, latest_path)
    return path


def find_latest_checkpoint(cfg: Config) -> Optional[str]:
    latest = os.path.join(cfg.checkpoint_dir, "latest.pt")
    if os.path.exists(latest):
        return latest
    candidates = sorted(glob.glob(os.path.join(cfg.checkpoint_dir, "checkpoint_epoch*.pt")))
    return candidates[-1] if candidates else None


def load_checkpoint(path: str, model: nn.Module, optimizer=None, scheduler=None,
                     map_location="cpu") -> Dict[str, Any]:
    state = torch.load(path, map_location=map_location)
    model.load_state_dict(state["model_state"])
    if optimizer is not None and state.get("optimizer_state") is not None:
        optimizer.load_state_dict(state["optimizer_state"])
    if scheduler is not None and state.get("scheduler_state") is not None:
        scheduler.load_state_dict(state["scheduler_state"])
    return state


# ---------------------------------------------------------------------
# CSV logging
# ---------------------------------------------------------------------
class CSVLogger:
    """Appends one row per call to a CSV file, creating headers on first write."""

    def __init__(self, path: str):
        self.path = path
        self._header_written = os.path.exists(path) and os.path.getsize(path) > 0

    def log(self, row: Dict[str, Any]):
        write_header = not self._header_written
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
                self._header_written = True
            writer.writerow(row)


class EarlyStopper:
    """Stops training when a monitored metric stops improving."""

    def __init__(self, patience: int, min_delta: float, mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = None
        self.num_bad_epochs = 0

    def step(self, value: float) -> bool:
        """Returns True if training should stop."""
        if self.best is None:
            self.best = value
            return False

        improved = (value < self.best - self.min_delta) if self.mode == "min" \
            else (value > self.best + self.min_delta)

        if improved:
            self.best = value
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        return self.num_bad_epochs >= self.patience
