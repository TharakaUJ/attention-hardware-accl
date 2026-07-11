# MobileCLIP Text-Embedding Refinement

Learns a small attention-based refinement network that maps frozen
MobileCLIP text-token embeddings onto a space that better aligns with a
fixed object vocabulary (COCO classes), supervised by soft relevance
scores.

## Pipeline

```
prompt -> MobileCLIP tokenizer -> MobileCLIP token embeddings (frozen)
       -> Transformer refinement network (trainable)
       -> pooling -> [projection head] -> [residual] -> L2 normalize
       -> cosine/dot similarity vs. all COCO class embeddings
       -> soft-target loss (KL / InfoNCE / MNRL / MSE / triplet / contrastive / cosine)
```

## Setup

```bash
pip install -r requirements.txt
```

Place `training_data.json` and `coco_classes.txt` in the project root (or
point `Config.training_data_path` / `Config.coco_classes_path` elsewhere).

## Run training

```bash
python train.py
```

All hyperparameters live in `config.py`'s `Config` dataclass — architecture
(layers, heads, pooling, positional embeddings, CLS token, projection head,
residual refinement, output normalization), loss/similarity choice,
optimizer/scheduler, mixed precision, gradient accumulation/clipping,
checkpointing, and logging. Nothing is hardcoded elsewhere; edit `Config`
or construct one programmatically:

```python
from config import Config
from train import main

cfg = Config(loss_type="infonce", pooling="cls", use_learned_cls_token=True,
             num_layers=4, num_heads=8)
main(cfg)
```

## File layout

| File | Responsibility |
|---|---|
| `config.py` | Single dataclass holding every hyperparameter |
| `mobileclip_wrapper.py` | Tokenization + frozen/unfrozen MobileCLIP token embeddings |
| `attention.py` | Positional embeddings, CLS token, configurable Transformer stack, pooling fns |
| `model.py` | Full refinement network combining the above |
| `losses.py` | Similarity functions + 7 selectable loss functions |
| `dataset.py` | JSON/txt loading, soft-label matrix construction, train/val split, embedding cache |
| `evaluator.py` | Top-K accuracy, Recall@K, MRR, avg cosine sim to positives |
| `utils.py` | Seeding, optimizer/scheduler factories, checkpoint save/load + auto-resume, CSV logging, early stopping |
| `train.py` | Wires everything together into the training/validation loop |

## Notes

- MobileCLIP is frozen by default (`Config.freeze_mobileclip = True`).
  Set it to `False` to fine-tune the backbone jointly with the refinement
  network — the training loop automatically includes MobileCLIP's
  parameters in the optimizer when this flag is off.
- COCO class embeddings are computed once and cached to
  `cache/class_embeddings_<model>.pt`; per-prompt token embeddings are
  cached under `cache/token_embeddings/` keyed by a hash of the token ids
  (caching is automatically disabled if the backbone is unfrozen, since
  its outputs then change every epoch).
- `mobileclip_wrapper.py._encode_tokens` assumes an OpenCLIP-style text
  tower (`token_embedding` -> `+ positional_embedding` -> `transformer` ->
  `ln_final`). If your installed `mobileclip` version exposes the text
  tower differently, that's the only method you need to adjust — every
  other file only depends on the wrapper's public interface
  (`tokenize`, `forward`, `embed_dim`).
