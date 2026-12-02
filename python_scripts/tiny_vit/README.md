# Tiny ViT (attention source for the hardware)

A tiny single-head Vision Transformer trained on MNIST / Fashion-MNIST. It provides the
*learned* Wq / Wk / Wv matrices and a real input token matrix X for the HDL attention block.

```
28x28 image -> 16 patches (7x7) -> Linear(49->D) + pos -> LayerNorm -> X [16 x D]
X -> Q = X Wq, K = X Wk, V = X Wv -> softmax(Q K^T / sqrt(D)) V      <- hardware
  -> residual -> MLP -> mean pool -> classifier (10 classes)
```

Defaults: N = 16 tokens, D = 64 (so 1/sqrt(D) = 1/8 is a right shift by 3), no Q/K/V bias,
no output projection.

## Train (on a GPU server)

```bash
pip install -r requirements.txt
python train.py --dataset mnist --epochs 15      # or --dataset fashion --epochs 30
```

## Export for the testbench

```bash
python export.py --ckpt checkpoints/tiny_vit_mnist.pt --index 0 --out hw_data
```

Produces `x.hex`, `wq.hex`, `wk.hex`, `wv.hex`, `golden_out.hex` (16-bit Q4.12 by default,
`--width/--frac` to change), float `golden_*.txt` intermediates, `params.vh`, `meta.json`
(includes test accuracy with float vs. quantized attention) and `sample.png` (image +
attention map).
