"""
config.py
=========
Single source of truth for every knob in this project.

Design rationale
-----------------
Rather than scattering hyperparameters across files ("magic numbers"), we
centralize everything in one dataclass. This makes experiments reproducible
(you can serialize a Config to JSON and ship it alongside a checkpoint) and
makes it trivial to sweep parameters from a script or CLI.

Usage
-----
    from config import Config
    cfg = Config()                 # sensible defaults
    cfg.loss_type = "infonce"      # override anything
    cfg.save("checkpoints/cfg.json")
    cfg2 = Config.load("checkpoints/cfg.json")
"""

from dataclasses import dataclass, asdict, field
from typing import Optional, Literal
import json
import os
import torch


PoolingType = Literal["cls", "mean", "last"]
LossType = Literal[
    "cosine_embedding",
    "infonce",
    "multiple_negatives_ranking",
    "kl_div",
    "mse",
    "triplet",
    "contrastive",
]
SimilarityType = Literal["cosine", "dot", "temp_cosine", "learnable_temp"]
OptimizerType = Literal["adamw", "adam", "sgd"]
SchedulerType = Literal["cosine", "linear", "step", "none"]
ActivationType = Literal["gelu", "relu", "silu"]


@dataclass
class Config:
    # ---------------------------------------------------------------
    # Data
    # ---------------------------------------------------------------
    training_data_path: str = "../data/training_data.json"
    coco_classes_path: str = "../data/coco_classes.txt"
    val_split: float = 0.1
    random_seed: int = 42
    num_workers: int = 4
    max_prompt_len: int = 77  # max tokens per prompt (MobileCLIP context length)

    # Caching. Because MobileCLIP is frozen, its outputs are deterministic
    # for a given input, so we can cache aggressively and never recompute.
    cache_dir: str = "cache"
    cache_token_embeddings: bool = True     # cache per-prompt token embeddings
    cache_class_embeddings: bool = True     # cache COCO class embeddings once

    # ---------------------------------------------------------------
    # MobileCLIP backbone
    # ---------------------------------------------------------------
    mobileclip_model_name: str = "mobileclip_s0"
    mobileclip_pretrained_path: Optional[str] = None  # path to .pt checkpoint
    freeze_mobileclip: bool = True   # unfreeze later via this flag if desired
    mobileclip_embed_dim: int = 512  # token embedding dim (model-dependent)

    # ---------------------------------------------------------------
    # Refinement network (the only trainable part by default)
    # ---------------------------------------------------------------
    hidden_dim: int = 512            # must match mobileclip_embed_dim unless
                                      # an input projection is used
    ffn_dim: int = 2048
    num_layers: int = 2
    num_heads: int = 1
    dropout: float = 0.1
    activation: ActivationType = "gelu"
    use_residual: bool = True
    norm_first: bool = True          # Pre-LN (True) vs Post-LN (False)

    pooling: PoolingType = "mean"
    use_learned_cls_token: bool = False   # only relevant if pooling == "cls"
    use_positional_embeddings: bool = True

    use_projection_head: bool = False
    projection_dim: Optional[int] = None  # defaults to hidden_dim if None

    use_residual_refinement: bool = True  # output = input_pooled + refinement
    output_dim: Optional[int] = None      # final embedding dim; defaults to hidden_dim
    normalize_output: bool = True

    # ---------------------------------------------------------------
    # Similarity
    # ---------------------------------------------------------------
    similarity_type: SimilarityType = "temp_cosine"
    temperature: float = 0.07          # used for temp_cosine (fixed)
    learnable_temperature_init: float = 0.07  # used for learnable_temp

    # ---------------------------------------------------------------
    # Loss
    # ---------------------------------------------------------------
    loss_type: LossType = "kl_div"
    triplet_margin: float = 0.2
    contrastive_margin: float = 0.5
    num_negatives: int = 5             # for triplet / multiple-negatives ranking
    soft_label_threshold: float = 0.5  # score above which a class counts as
                                        # a "positive" for hard-label losses

    # ---------------------------------------------------------------
    # Optimization
    # ---------------------------------------------------------------
    optimizer: OptimizerType = "adamw"
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    momentum: float = 0.9              # only used by SGD
    scheduler: SchedulerType = "cosine"
    warmup_steps: int = 100
    grad_clip_norm: Optional[float] = 1.0
    grad_accumulation_steps: int = 1
    mixed_precision: bool = True

    # ---------------------------------------------------------------
    # Training loop
    # ---------------------------------------------------------------
    batch_size: int = 32
    epochs: int = 10
    checkpoint_interval: int = 1        # epochs between checkpoint saves
    validation_interval: int = 1        # epochs between validation runs
    early_stopping_patience: int = 8    # epochs with no val improvement
    early_stopping_min_delta: float = 1e-4

    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    resume_from: Optional[str] = None   # explicit checkpoint path, or None to
                                         # auto-resume from latest in checkpoint_dir

    use_tensorboard: bool = True
    use_csv_log: bool = True
    log_every_n_steps: int = 10

    # ---------------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------------
    eval_top_k: tuple = (1, 3, 5)
    recall_k: tuple = (1, 5, 10)

    # ---------------------------------------------------------------
    # Device
    # ---------------------------------------------------------------
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    # -----------------------------------------------------------------
    def __post_init__(self):
        if self.output_dim is None:
            self.output_dim = self.hidden_dim
        if self.projection_dim is None:
            self.projection_dim = self.hidden_dim
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**data)
