"""
The whole tiny ViT in numpy, with the attention either in float or exactly as the
accelerator computes it (attn_int8.py).

    image 28x28 -> 16 patches of 7x7 -> Linear(49 -> 64) + pos
        -> LayerNorm -> attention -> residual          <- accelerator
        -> LayerNorm -> MLP (64 -> 128, GELU, -> 64) -> residual
        -> LayerNorm -> mean over tokens -> Linear(64 -> 10)
(python_scripts/tiny_vit/model.py on the soc-backup branch; pixels in [0, 1].)

    python3 model/vit_mnist.py --ckpt <tiny_vit_mnist.pt>   export data/vit_mnist.npz
    python3 model/vit_mnist.py                               test accuracy on MNIST

The checkpoint is a PyTorch zip; it is read here without torch (pickle + raw storages).
"""

import argparse
import gzip
import os
import pickle
import zipfile

import numpy as np

import attn_int8 as A

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NPZ = os.path.join(ROOT, "data", "vit_mnist.npz")
# Set this to the folder with your MNIST test files (plain or .gz):
#   t10k-images-idx3-ubyte, t10k-labels-idx1-ubyte
MNIST = ""
PATCH = 7


# ---------------- checkpoint without torch ----------------
def load_checkpoint(path):
    z = zipfile.ZipFile(path)
    prefix = z.namelist()[0].split("/")[0]
    dtypes = {"FloatStorage": np.float32, "LongStorage": np.int64, "IntStorage": np.int32}

    def rebuild(storage, offset, size, stride, *_):
        item = storage.itemsize
        return np.lib.stride_tricks.as_strided(storage[offset:], shape=size,
                                               strides=[s * item for s in stride]).copy()

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return rebuild
            if module == "torch" and name in dtypes:
                return name
            if module == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            raise pickle.UnpicklingError(f"unexpected {module}.{name}")

        def persistent_load(self, pid):
            _, storage_type, key, _, _ = pid
            return np.frombuffer(z.read(f"{prefix}/data/{key}"), dtype=dtypes[storage_type])

    return Unpickler(z.open(f"{prefix}/data.pkl")).load()


# ---------------- MNIST ----------------
def load_mnist(split="t10k"):
    def read(name):
        p = os.path.join(MNIST, name)
        return open(p, "rb").read() if os.path.exists(p) else gzip.open(p + ".gz").read()
    img = np.frombuffer(read(f"{split}-images-idx3-ubyte"), np.uint8, offset=16).reshape(-1, 28, 28)
    lab = np.frombuffer(read(f"{split}-labels-idx1-ubyte"), np.uint8, offset=8)
    return img, lab


# ---------------- the model ----------------
def patchify(img):
    """28x28 uint8 -> 16 x 49 in [0, 1], patches row-major, pixels row-major in a patch"""
    x = img.astype(np.float32) / 255.0
    return x.reshape(4, PATCH, 4, PATCH).transpose(0, 2, 1, 3).reshape(16, PATCH * PATCH)


def layer_norm(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def gelu(x):
    from math import erf
    return 0.5 * x * (1.0 + np.vectorize(erf)(x / np.sqrt(2.0)))


def attention_float(x, p):
    q, k, v = x @ p["attn.q.weight"].T, x @ p["attn.k.weight"].T, x @ p["attn.v.weight"].T
    s = q @ k.T / 8.0
    e = np.exp(s - s.max(1, keepdims=True))
    return (e / e.sum(1, keepdims=True)) @ v


def forward(img, p, attention):
    x = patchify(img) @ p["embed.weight"].T + p["embed.bias"] + p["pos"][0]
    x = x + attention(layer_norm(x, p["norm1.weight"], p["norm1.bias"]))
    h = layer_norm(x, p["norm2.weight"], p["norm2.bias"])
    h = gelu(h @ p["mlp.0.weight"].T + p["mlp.0.bias"]) @ p["mlp.2.weight"].T + p["mlp.2.bias"]
    x = x + h
    x = layer_norm(x, p["norm_out.weight"], p["norm_out.bias"]).mean(0)
    return x @ p["head.weight"].T + p["head.bias"]


def int8_attention(sc):
    """attention as the accelerator computes it, dequantized back to float"""
    w = A.load_weights()
    return lambda x: A.attention_int8(x, w, sc)["o"] * sc["o"]


def trained_scales():
    w = A.load_weights()
    cases = [A.load_case(n) for n in range(A.N_CASES)]
    return A.calibrate(w, [c[0] for c in cases], [c[1] for c in cases])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="export this checkpoint to data/vit_mnist.npz first")
    ap.add_argument("-n", type=int, default=10000, help="test images to evaluate")
    args = ap.parse_args()

    if args.ckpt:
        ck = load_checkpoint(args.ckpt)
        p = {k: np.asarray(v, np.float32) for k, v in ck["model"].items()}
        np.savez(NPZ, **p)
        print(f"exported {len(p)} tensors to {os.path.relpath(NPZ)}:",
              ", ".join(f"{k}{list(v.shape)}" for k, v in p.items()))
    p = dict(np.load(NPZ))

    # same model as the accelerator's data? (data/ holds Q4.12-rounded copies)
    w = A.load_weights()
    for n in "qkv":
        print(f"W{n} vs data/weights: max diff {np.abs(p[f'attn.{n}.weight'] - w[n]).max():.6f}")
    img, lab = load_mnist()
    x0 = layer_norm(patchify(img[0]) @ p["embed.weight"].T + p["embed.bias"] + p["pos"][0],
                    p["norm1.weight"], p["norm1.bias"])
    print(f"X of test image 0 vs data/case0: max diff {np.abs(x0 - A.load_case(0)[0]).max():.6f}")

    sc = trained_scales()
    att8 = int8_attention(sc)
    n = args.n
    ok_f = ok_8 = same = 0
    for i in range(n):
        a = int(np.argmax(forward(img[i], p, lambda x: attention_float(x, p))))
        b = int(np.argmax(forward(img[i], p, att8)))
        ok_f += a == lab[i]
        ok_8 += b == lab[i]
        same += a == b
    print(f"{n} MNIST test images: float {100 * ok_f / n:.2f} %, "
          f"int8 attention (accelerator) {100 * ok_8 / n:.2f} %, same prediction {100 * same / n:.2f} %")


if __name__ == "__main__":
    main()
