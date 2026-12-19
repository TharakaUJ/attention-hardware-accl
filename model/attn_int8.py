"""
Int8 reference model of attention on the GEMM accelerator.

    O = softmax(Q K^T / sqrt(64)) V      Q = X Wq^T,  K = X Wk^T,  V = X Wv^T

This file grows step by step. Right now it only loads the trained data and converts it
to int8.

Data files (data/, copied from soc-backup):
    weights/w{q,k,v}.hex       64 x 64, W[out][in] (PyTorch nn.Linear layout)
    case<n>/x.hex              16 x 64, X[token][feature]
    case<n>/golden_float.hex   16 x 64, float64 attention output O
Each line is one signed 16-bit value in Q4.12 (real value = raw / 4096).
"""

import os

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
N_TOK, DIM = 16, 64
N_CASES = 5


def read_q412(path, shape):
    """Read a Q4.12 hex file and return the real values as float64."""
    with open(path) as f:
        raw = np.array([int(line, 16) for line in f.read().split()], dtype=np.int64)
    raw = np.where(raw >= 0x8000, raw - 0x10000, raw)   # 16-bit two's complement
    return raw.reshape(shape) / 4096.0


def load_weights():
    return {n: read_q412(f"{DATA}/weights/w{n}.hex", (DIM, DIM)) for n in "qkv"}


def load_case(n):
    x = read_q412(f"{DATA}/case{n}/x.hex", (N_TOK, DIM))
    o = read_q412(f"{DATA}/case{n}/golden_float.hex", (N_TOK, DIM))
    return x, o


# ---------------------------------------------------------------------------------------
# int8 quantization: symmetric, one scale per tensor
#     real value  ~=  q * scale,   q in -127..127
# -127 (not -128) keeps the range symmetric, so q and -q are both representable.
# ---------------------------------------------------------------------------------------
def scale_for(max_abs):
    return max_abs / 127.0


def to_int8(x, scale):
    return np.clip(np.rint(x / scale), -127, 127).astype(np.int64)


if __name__ == "__main__":
    w = load_weights()
    xs = [load_case(n)[0] for n in range(N_CASES)]

    # X gets one fixed scale for all inputs (the hardware cannot measure each input
    # first). Here it is calibrated on the 5 cases; later on many MNIST images.
    sx = scale_for(max(np.abs(x).max() for x in xs))
    print(f"X     max|x| {sx * 127:.4f}  scale {sx:.6f}")

    for n in "qkv":
        s = scale_for(np.abs(w[n]).max())
        err = np.abs(to_int8(w[n], s) * s - w[n]).max()
        print(f"W{n}    max|w| {s * 127:.4f}  scale {s:.6f}  max rounding error {err:.6f}")
