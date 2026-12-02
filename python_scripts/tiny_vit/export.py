"""
Export the attention block of a trained TinyViT as fixed-point hex files for the HDL testbench.

    python export.py --ckpt checkpoints/tiny_vit_mnist.pt --index 0 --out hw_data

Writes (all matrices row-major, one value per line, two's-complement hex, WIDTH bits, FRAC
fractional bits):
    x.hex                 X   [N x D]  attention input tokens (after embed + pos + LayerNorm)
    wq.hex, wk.hex, wv.hex     [D x D]  laid out so that Q = X @ Wq (i.e. nn.Linear weight^T)
    golden_out.hex        O   [N x D]  softmax(Q K^T / sqrt(D)) V, computed from the quantized X/W
    golden_*.txt          float versions of q, k, v, scores, attn, out (for debugging / tolerance)
    params.vh             localparams N, D, WIDTH, FRAC, SCALE_SHIFT
    meta.json             label, prediction, quantization error, test accuracy float vs quantized
    sample.png            input image + attention map (if matplotlib is available)
"""

import argparse
import json
import math
import os

import numpy as np
import torch
from torchvision import datasets, transforms

from model import TinyViT

DATASETS = {"mnist": datasets.MNIST, "fashion": datasets.FashionMNIST}


def quantize(t: torch.Tensor, width: int, frac: int):
    """Round to signed fixed point; returns (integer tensor, saturation count)."""
    lo, hi = -(1 << (width - 1)), (1 << (width - 1)) - 1
    q = torch.round(t * (1 << frac))
    sat = int(((q < lo) | (q > hi)).sum())
    return q.clamp(lo, hi).to(torch.int64), sat


def dequantize(q: torch.Tensor, frac: int) -> torch.Tensor:
    return q.to(torch.float32) / (1 << frac)


def write_hex(path: str, q: torch.Tensor, width: int):
    digits = (width + 3) // 4
    mask = (1 << width) - 1
    with open(path, "w") as f:
        for v in q.flatten().tolist():
            f.write(f"{v & mask:0{digits}x}\n")


def write_txt(path: str, t: torch.Tensor):
    np.savetxt(path, t.detach().cpu().numpy().reshape(t.shape[-2], -1), fmt="%.6f")


def attention(x, wq, wk, wv):
    q, k, v = x @ wq, x @ wk, x @ wv
    scores = q @ k.transpose(-2, -1) / math.sqrt(x.shape[-1])
    attn = scores.softmax(-1)
    return {"q": q, "k": k, "v": v, "scores": scores, "attn": attn, "out": attn @ v}


@torch.no_grad()
def accuracy(model, loader, width=None, frac=None):
    """Test accuracy; if width/frac are given, the attention input X and Wq/Wk/Wv are quantized."""
    model.eval()
    hooks, saved = [], {}
    if width is not None:
        for name in ("q", "k", "v"):
            lin = getattr(model.attn, name)
            saved[name] = lin.weight.clone()
            lin.weight.copy_(dequantize(quantize(lin.weight, width, frac)[0], frac))
        hooks.append(model.norm1.register_forward_hook(
            lambda m, i, o: dequantize(quantize(o, width, frac)[0], frac)))
    correct = total = 0
    for x, y in loader:
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    for h in hooks:
        h.remove()
    for name, w in saved.items():
        getattr(model.attn, name).weight.copy_(w)
    return correct / total


def save_plot(path, img, attn, label, pred):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    n = int(math.isqrt(attn.shape[0]))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
    ax[0].imshow(img, cmap="gray")
    ax[0].set_title(f"label {label}, pred {pred}")
    ax[1].imshow(attn, cmap="viridis")
    ax[1].set_title("attention [query x key]")
    ax[1].set_xlabel("key token")
    ax[1].set_ylabel("query token")
    # how much attention each patch receives, averaged over all queries
    ax[2].imshow(attn.mean(0).reshape(n, n), cmap="viridis")
    ax[2].set_title("mean attention received per patch")
    for a in (ax[0], ax[2]):
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--index", type=int, default=0, help="test-set image to export")
    ap.add_argument("--width", type=int, default=16, help="fixed-point word width")
    ap.add_argument("--frac", type=int, default=12, help="fractional bits (Q(width-frac).frac)")
    ap.add_argument("--out", default="hw_data")
    ap.add_argument("--skip-eval", action="store_true", help="skip full test-set accuracy check")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    model = TinyViT(dim=ck["dim"])
    model.load_state_dict(ck["model"])
    model.eval()

    test = DATASETS[ck["dataset"]](args.data_root, train=False, download=True,
                                   transform=transforms.ToTensor())
    img, label = test[args.index]

    with torch.no_grad():
        x = model.attention_input(img[None])[0]                    # [N, D]
        # nn.Linear computes x @ W^T, so the hardware matrices are the transposes
        w = {n: getattr(model.attn, n).weight.T.contiguous() for n in ("q", "k", "v")}
        pred = int(model(img[None]).argmax(1))

    xq, sat_x = quantize(x, args.width, args.frac)
    wq = {n: quantize(t, args.width, args.frac) for n, t in w.items()}
    sats = {"x": sat_x, **{f"w{n}": s for n, (_, s) in wq.items()}}

    ref_float = attention(x, w["q"], w["k"], w["v"])
    ref_quant = attention(dequantize(xq, args.frac),
                          *(dequantize(wq[n][0], args.frac) for n in ("q", "k", "v")))
    outq, sat_out = quantize(ref_quant["out"], args.width, args.frac)
    sats["golden_out"] = sat_out

    os.makedirs(args.out, exist_ok=True)
    write_hex(f"{args.out}/x.hex", xq, args.width)
    for n, (q, _) in wq.items():
        write_hex(f"{args.out}/w{n}.hex", q, args.width)
    write_hex(f"{args.out}/golden_out.hex", outq, args.width)
    for name, t in ref_quant.items():
        write_txt(f"{args.out}/golden_{name}.txt", t)

    n_tok, dim = x.shape
    shift = math.log2(math.sqrt(dim))
    with open(f"{args.out}/params.vh", "w") as f:
        f.write(f"localparam N = {n_tok};\n")
        f.write(f"localparam D = {dim};\n")
        f.write(f"localparam WIDTH = {args.width};\n")
        f.write(f"localparam FRAC = {args.frac};\n")
        if shift.is_integer():
            f.write(f"// 1/sqrt(D) = 2^-{int(shift)}\n")
            f.write(f"localparam SCALE_SHIFT = {int(shift)};\n")
        else:
            f.write(f"// 1/sqrt(D) = {1 / math.sqrt(dim):.6f} is not a power of two\n")

    meta = {
        "checkpoint": args.ckpt, "dataset": ck["dataset"], "index": args.index,
        "label": int(label), "pred": pred, "N": n_tok, "D": dim,
        "width": args.width, "frac": args.frac, "saturated_values": sats,
        "max_abs": {k: float(v.abs().max()) for k, v in [("x", x), *((f"w{n}", t) for n, t in w.items())]},
        "out_max_abs_err_quant_vs_float":
            float((ref_quant["out"] - ref_float["out"]).abs().max()),
    }
    if not args.skip_eval:
        loader = torch.utils.data.DataLoader(test, batch_size=1000)
        meta["test_acc_float"] = accuracy(model, loader)
        meta["test_acc_quant_attn"] = accuracy(model, loader, args.width, args.frac)
    with open(f"{args.out}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    save_plot(f"{args.out}/sample.png", img[0].numpy(), ref_quant["attn"].numpy(), label, pred)
    print(json.dumps(meta, indent=2))
    if any(sats.values()):
        print("WARNING: some values saturated; consider fewer --frac bits")


if __name__ == "__main__":
    main()
