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


# ---------------------------------------------------------------------------------------
# REQUANT: int32 accumulator -> int8, bit-exact copy of hardware/rtl/quantizer/quantizer.sv
#
# A GEMM gives acc = sum(qa * qb), whose real value is acc * sa * sb. To store it as int8
# with output scale so we need  q = acc * M  with the real number  M = sa * sb / so.
# The hardware cannot multiply by a real number, so M is written as  multiplier / 2^shift.
# ---------------------------------------------------------------------------------------
def requant_params(m):
    """Real scale 0 < m < 1 -> (multiplier, shift) with m ~= multiplier / 2^shift.

    shift is made as large as possible while multiplier still fits in a signed 32-bit
    register (< 2^31), so the multiplier keeps ~31 significant bits.
    """
    assert 0 < m < 1
    shift = 0
    while shift < 62 and round(m * 2 ** (shift + 1)) < 2 ** 31:
        shift += 1
    return round(m * 2 ** shift), shift


def requant(acc, multiplier, shift, zero_point=0, relu=False):
    """Same arithmetic as quantizer.sv: round half up, arithmetic shift, clamp."""
    acc = np.asarray(acc, dtype=np.int64)
    prod = acc * multiplier                       # fits in int64 for |acc|, |mult| < 2^31
    if shift == 0:
        r = prod
    else:
        r = (prod + (1 << (shift - 1))) >> shift  # numpy >> on int64 is arithmetic
    r = r + zero_point
    lo = zero_point if relu else -128
    return np.clip(r, lo, 127)


# ---------------------------------------------------------------------------------------
# The attention, split the way it will run:
#   accelerator   int8 x int8 GEMMs with int32 sums, REQUANT to int8
#   Nios V        softmax in float
#
#   Q, K, V   GEMM (X, W) -> REQUANT -> int8
#   S         GEMM (Q, K) -> int32 read by the Nios (STORE), not requantized
#   P         Nios: softmax(S * sq * sk / 8) -> int8 0..127   (scale 1/127)
#   O         GEMM (P, V) -> REQUANT -> int8
# ---------------------------------------------------------------------------------------
P_LEVELS = 127          # P in 0..127: the GEMM inputs are signed int8, so 7 bits for 0..1


def gemm(a, b):
    """C = A . B^T with int8 inputs and int32 sums (the accelerator's GEMM).

    The B^T form matches W[out][in]. How the tiles are laid out in memory is decided
    later; the result is the same.
    """
    acc = np.asarray(a, dtype=np.int64) @ np.asarray(b, dtype=np.int64).T
    assert np.abs(acc).max() < 2 ** 31            # fits the int32 accumulators
    return acc


def calibrate(w, xs, golden):
    """Fixed scales for every int8 tensor, from the largest real value seen."""
    sc = {"x": scale_for(max(np.abs(x).max() for x in xs))}
    for n in "qkv":
        sc["w" + n] = scale_for(np.abs(w[n]).max())
        sc[n] = scale_for(max(np.abs(x @ w[n].T).max() for x in xs))   # Q, K, V outputs
    sc["o"] = scale_for(max(np.abs(o).max() for o in golden))
    return sc


def attention_int8(x, w, sc):
    t = {"x": to_int8(x, sc["x"])}

    # Q, K, V: acc has real value acc * sx * sw, wanted as int8 with scale s{q,k,v}
    for n in "qkv":
        wq = to_int8(w[n], sc["w" + n])
        mult, sh = requant_params(sc["x"] * sc["w" + n] / sc[n])
        t[n] = requant(gemm(t["x"], wq), mult, sh)

    # S stays int32; the Nios turns it into real scores (1/sqrt(64) = 1/8 folded in)
    t["s"] = gemm(t["q"], t["k"])
    s = t["s"] * (sc["q"] * sc["k"] / 8)

    # softmax on the Nios, result stored as int8 0..127
    e = np.exp(s - s.max(axis=1, keepdims=True))
    p = e / e.sum(axis=1, keepdims=True)
    t["p"] = np.rint(p * P_LEVELS).astype(np.int64)

    # O = P V. gemm() wants the second operand as rows of the reduction index, so V^T
    mult, sh = requant_params(sc["v"] / P_LEVELS / sc["o"])
    t["o"] = requant(gemm(t["p"], t["v"].T), mult, sh)
    return t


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

    # REQUANT check on known numbers
    mult, sh = requant_params(0.25)
    assert (mult, sh) == (2 ** 30, 32), (mult, sh)
    assert list(requant([4, 5, 6, -6, -5, 1000, -1000], mult, sh)) == [1, 1, 2, -1, -1, 127, -128]
    assert list(requant([-5, 3], mult, sh, zero_point=10, relu=True)) == [10, 11]
    m = 0.0123456
    mult, sh = requant_params(m)
    print(f"REQUANT  M {m} -> multiplier {mult}, shift {sh}  (relative error {abs(mult / 2 ** sh - m) / m:.1e})")

    # full attention vs the float64 golden
    cases = [load_case(n) for n in range(N_CASES)]
    sc = calibrate(w, [c[0] for c in cases], [c[1] for c in cases])
    print("\ncase  max|O|   max err  mean err  mean err / mean|O|")
    for n, (x, golden) in enumerate(cases):
        o = attention_int8(x, w, sc)["o"] * sc["o"]
        err = np.abs(o - golden)
        print(f"{n:4}  {np.abs(golden).max():6.3f}  {err.max():8.4f}  {err.mean():8.4f}"
              f"  {err.mean() / np.abs(golden).mean():8.1%}")
