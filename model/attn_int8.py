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
#   Nios V        softmax in integers (softmax_fixed; later an accelerator instruction)
#
#   Q, K, V   GEMM (X, W) -> REQUANT -> int8
#   S         GEMM (Q, K) -> int32 read by the Nios (STORE), not requantized
#   P         Nios: softmax_fixed(S), real scores S * sq * sk / 8 -> int8 0..127   (scale 1/127)
#   O         GEMM (P, V) -> REQUANT -> int8
# ---------------------------------------------------------------------------------------
P_LEVELS = 127          # P in 0..127: the GEMM inputs are signed int8, so 7 bits for 0..1


# ---------------------------------------------------------------------------------------
# Softmax in integers, one row of S at a time. C (Nios V) and the RTL do exactly this.
#
#   real score s = S * c   with c = sq * sk / 8, and softmax(s) = e^(s - max) / sum
#
#   1. y = max(S) - S                        int, >= 0
#   2. t = y * c * log2(e), fixed point      t = REQUANT-style (y * mult + half) >> shift,
#      with EXP_FRAC fraction bits           mult / 2^shift = c * log2(e) * 2^EXP_FRAC
#   3. e^(s - max) = 2^-t = 2^-n * 2^-f      n = t >> EXP_FRAC, f = t & (2^EXP_FRAC - 1)
#      e = EXP_TABLE[f] >> n                 EXP_TABLE[f] = 2^-(f / 2^EXP_FRAC) in Q15
#      (0 when n >= 16: the table holds at most 2^15)
#   4. r = (127 << RECIP_SHIFT) // sum(e)    one division per row
#      P = (e * r + half) >> RECIP_SHIFT     a multiply per element, P in 0..127
#
# Sizes: e <= 2^15, sum <= 16 * 2^15 = 2^19, r < 2^16, e * r < 2^31 (fits uint32).
# ---------------------------------------------------------------------------------------
EXP_FRAC = 8                                    # 256-entry table
EXP_ONE = 1 << 15                               # 1.0 in the table (Q15)
EXP_TABLE = [round(EXP_ONE * 2 ** (-f / 2 ** EXP_FRAC)) for f in range(2 ** EXP_FRAC)]
RECIP_SHIFT = 24


def softmax_params(c):
    """(mult, shift) for step 2, from the real scale c of one S unit."""
    return requant_params(c * np.log2(np.e) * 2 ** EXP_FRAC)


def softmax_fixed(s, mult, shift):
    """Rows of int32 S -> P in 0..127, bit-exact definition (see above)."""
    s = np.asarray(s, dtype=np.int64)
    y = s.max(axis=1, keepdims=True) - s
    t = (y * mult + (1 << (shift - 1))) >> shift
    n, f = t >> EXP_FRAC, t & (2 ** EXP_FRAC - 1)
    e = np.where(n < 16, np.array(EXP_TABLE)[f] >> np.minimum(n, 15), 0)
    r = (P_LEVELS << RECIP_SHIFT) // e.sum(axis=1, keepdims=True)
    assert (e * r).max() < 2 ** 31                # fits uint32 in C / RTL
    return (e * r + (1 << (RECIP_SHIFT - 1))) >> RECIP_SHIFT


def softmax_float(s, c):
    """The float softmax this replaces, for comparison."""
    s = s * c
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return np.rint(e / e.sum(axis=1, keepdims=True) * P_LEVELS).astype(np.int64)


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

    # S stays int32; one S unit is c in real score (1/sqrt(64) = 1/8 folded in)
    t["s"] = gemm(t["q"], t["k"])
    c = sc["q"] * sc["k"] / 8

    # softmax in integers (softmax_fixed above), result int8 0..127
    t["p"] = softmax_fixed(t["s"], *softmax_params(c))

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
