"""
Generate the tracked test vectors in data/ from a trained TinyViT checkpoint.

    python model/gen_vectors.py --ckpt python_scripts/tiny_vit/checkpoints/tiny_vit_mnist.pt

    data/weights/wq.hex wk.hex wv.hex   4096 lines each: W[out][in], row-major, Q4.12
    data/case<n>/x.hex                  1024 lines: X [16][64], the attention input tokens
    data/case<n>/golden.hex             1024 lines: O [16][64] from the bit-exact model (RTL must match exactly)
    data/case<n>/golden_float.hex       1024 lines: O from float64 attention on the same X/W, rounded to Q4.12
    data/manifest.json                  per-case label/prediction and error statistics

Hex format: one signed 16-bit value per line, two's complement, 4 hex digits ($readmemh friendly).
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torchvision import datasets, transforms

import attn_ref as R

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python_scripts", "tiny_vit"))
from model import TinyViT  # noqa: E402  (the training-side model definition)


def write_hex(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for v in np.asarray(arr).astype(np.int64).flatten():
            f.write(f"{int(v) & 0xFFFF:04x}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", default=os.path.join(HERE, "..", "python_scripts", "tiny_vit", "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--cases", type=int, default=5, help="first N MNIST test images")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    model = TinyViT(dim=ck["dim"])
    model.load_state_dict(ck["model"])
    model.eval()
    assert ck["dim"] == R.DIM, "the hardware is built for D = 64"

    test = datasets.MNIST(args.data_root, train=False, download=True, transform=transforms.ToTensor())

    # weights in the nn.Linear layout [out][in] -- exactly what the engine's B operand wants
    w = {n: R.quantize(getattr(model.attn, n).weight.detach().numpy()) for n in ("q", "k", "v")}
    for n, m in w.items():
        write_hex(f"{args.out}/weights/w{n}.hex", m)

    manifest = {"format": "Q4.12 int16", "layout": "W[out][in] row-major; X[token][feature]",
                "weight_max_abs": {n: float(np.abs(m).max()) / (1 << R.FRAC) for n, m in w.items()},
                "cases": []}
    for idx in range(args.cases):
        img, label = test[idx]
        with torch.no_grad():
            x_float = model.attention_input(img[None])[0]
            o_torch = model.attn(x_float[None])[0].numpy()    # the real, unquantized model output
            pred = int(model(img[None]).argmax(1))
        x = R.quantize(x_float.numpy())
        hw = R.attention_hw(x, w["q"], w["k"], w["v"])
        fl = R.attention_float(x, w["q"], w["k"], w["v"])
        gold_float = R.quantize(fl["o"])

        d = f"{args.out}/case{idx}"
        write_hex(f"{d}/x.hex", x)
        write_hex(f"{d}/golden.hex", hw["o"])
        write_hex(f"{d}/golden_float.hex", gold_float)

        err_float = np.abs(hw["o"] - gold_float)
        err_torch = np.abs(R.dequantize(hw["o"]) - o_torch) * (1 << R.FRAC)
        sat = int((np.abs(np.concatenate([hw[k].ravel() for k in ("q", "k", "vt", "s", "o")])) >= 32767).sum())
        manifest["cases"].append({
            "mnist_test_index": idx, "label": int(label), "pred": pred,
            "max_err_vs_float64_lsb": int(err_float.max()),
            "mean_err_vs_float64_lsb": round(float(err_float.mean()), 4),
            "max_err_vs_unquantized_torch_lsb": round(float(err_torch.max()), 3),
            "saturated_values": sat,
        })
        print(f"case{idx}: label {label} pred {pred}  HW vs float64 max {err_float.max()} LSB, "
              f"HW vs unquantized torch max {err_torch.max():.2f} LSB, saturated {sat}")

    with open(f"{args.out}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
