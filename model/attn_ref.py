"""
Bit-exact integer reference model of the attention accelerator.

This file is the *specification* of the hardware: every rounding, shift and table below is
reproduced exactly by the RTL, and the testbenches compare the RTL against this model.

    O = softmax(Q K^T / sqrt(64)) V      with  Q = X Wq^T,  K = X Wk^T,  V = X Wv^T

Data format
    X, W, Q, K, V, S, O   signed 16-bit Q4.12  (value = raw / 4096, range [-8, 8))
    P (softmax output)     signed 16-bit Q1.15  (value = raw / 32768, 0 .. 32767)
Weights use the PyTorch nn.Linear layout: w[out][in] (one output feature per row).

Every matrix product is the same engine operation  C = sat16(round(A . B^T >> shift)):

    phase  A        B        C        shift   note
    Q      X        Wq       Q        12      Q24 products -> Q12
    K      X        Wk       K        12
    VT     Wv       X        V^T      12      computed as Wv.X^T so V comes out transposed
    S      Q        K        S        15      12 + 3: the 1/sqrt(64) = 2^-3 scale is folded in
    PV     P        V^T      O        15      Q27 products -> Q12

Between S and PV the accelerator runs a row-wise softmax:
    d = max(s) - s            (unsigned, Q4.12, 0..65535)
    e = EXP(d)                (unsigned Q1.15, 0..32768)  table + linear interpolation
    p = min((e << 15) // sum(e), 32767)
"""

import math

import numpy as np

N_TOK = 16                # tokens (= datapath lanes, one memory word holds one token row chunk)
DIM = 64                  # model / head dimension
LANES = 16                # elements per memory word
FRAC = 12                 # fractional bits of Q4.12
P_FRAC = 15               # fractional bits of the softmax output (Q1.15)
SCORE_SHIFT = FRAC + 3    # 2^-3 = 1/sqrt(64) folded into the score rounding shift
INT16_MIN, INT16_MAX = -32768, 32767

EXP_IDX_BITS = 9          # exp table index  = d[15:7]  -> 512 segments of 1/32
EXP_REM_BITS = 7          # interpolation fraction = d[6:0]
EXP_ROUND = 1 << (EXP_REM_BITS - 1)


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def quantize(x, frac=FRAC):
    """float -> saturated signed 16-bit fixed point (round to nearest)."""
    return np.clip(np.rint(np.asarray(x, dtype=np.float64) * (1 << frac)),
                   INT16_MIN, INT16_MAX).astype(np.int64)


def dequantize(q, frac=FRAC):
    return np.asarray(q, dtype=np.float64) / (1 << frac)


def sat16(v):
    return np.clip(v, INT16_MIN, INT16_MAX)


def round_shift(acc, shift):
    """Arithmetic right shift with round-half-up, as the engine's output stage does."""
    return (acc + (1 << (shift - 1))) >> shift


def dot_nt(a, b):
    """Exact integer  A . B^T  (batched over leading dims).

    Products are < 2^30 and sums < 2^38, so float64 BLAS is exact and much faster than
    numpy's int64 matmul.
    """
    r = np.matmul(np.asarray(a, dtype=np.float64),
                  np.swapaxes(np.asarray(b, dtype=np.float64), -1, -2))
    return r.astype(np.int64)


def matmul_nt(a, b, shift):
    """The accelerator's matrix-multiply engine:  C[i,j] = sat16(round(sum_k a[i,k] b[j,k] >> shift))."""
    return sat16(round_shift(dot_nt(a, b), shift))


# ---------------------------------------------------------------------------------------
# exp table (hardware ROM contents)
# ---------------------------------------------------------------------------------------
def exp_tables(idx_bits=EXP_IDX_BITS, rem_bits=EXP_REM_BITS):
    """Return (T, slope): T[u] = round(2^15 exp(-u/2^(FRAC-rem_bits))), slope[u] = T[u] - T[u+1]."""
    n = 1 << idx_bits
    step = 1.0 / (1 << (FRAC - rem_bits))
    t = [int(math.floor((1 << P_FRAC) * math.exp(-u * step) + 0.5)) for u in range(n + 1)]
    slope = [t[u] - t[u + 1] for u in range(n)]
    return np.array(t[:n], dtype=np.int64), np.array(slope, dtype=np.int64)


_T, _SLOPE = exp_tables()


def exp_rom_words():
    """The 27-bit ROM words {T[15:0], slope[10:0]} written to rtl/attn/exp_rom.hex."""
    assert _SLOPE.max() < (1 << 11) and _T.max() <= (1 << 15)
    return [(int(t) << 11) | int(s) for t, s in zip(_T, _SLOPE)]


def exp_q15(d):
    """exp(-d/4096) as unsigned Q1.15, d = unsigned Q4.12 distance below the row maximum."""
    d = np.asarray(d, dtype=np.int64)
    u, r = d >> EXP_REM_BITS, d & ((1 << EXP_REM_BITS) - 1)
    return _T[u] - ((_SLOPE[u] * r + EXP_ROUND) >> EXP_REM_BITS)


# ---------------------------------------------------------------------------------------
# softmax and the full attention
# ---------------------------------------------------------------------------------------
def softmax_q15(s):
    """Row-wise (last axis) softmax of Q4.12 scores -> Q1.15 probabilities."""
    s = np.asarray(s, dtype=np.int64)
    d = s.max(axis=-1, keepdims=True) - s
    e = exp_q15(d)
    total = e.sum(axis=-1, keepdims=True)          # >= 2^15 because the max element gives e = 2^15
    return np.minimum((e << P_FRAC) // total, INT16_MAX)


def attention_hw(x, wq, wk, wv):
    """Run the whole accelerator pipeline. x: [..., 16, 64]; w*: [64, 64] (out, in)."""
    q = matmul_nt(x, wq, FRAC)
    k = matmul_nt(x, wk, FRAC)
    vt = matmul_nt(wv, x, FRAC)
    s = matmul_nt(q, k, SCORE_SHIFT)
    p = softmax_q15(s)
    o = matmul_nt(p, vt, P_FRAC)
    return {"q": q, "k": k, "vt": vt, "s": s, "p": p, "o": o}


def attention_float(x, wq, wk, wv):
    """Textbook float64 attention on dequantized operands (independent reference)."""
    x, wq, wk, wv = (dequantize(t) for t in (x, wq, wk, wv))
    q, k, v = x @ wq.T, x @ wk.T, x @ wv.T
    sc = q @ np.swapaxes(k, -1, -2) / math.sqrt(x.shape[-1])
    sc -= sc.max(axis=-1, keepdims=True)
    p = np.exp(sc)
    p /= p.sum(axis=-1, keepdims=True)
    return {"q": q, "k": k, "v": v, "s": sc, "p": p, "o": p @ v}


if __name__ == "__main__":
    # quick self-check on random data: hardware model vs float reference
    rng = np.random.default_rng(1)
    x = quantize(rng.normal(0, 0.8, (N_TOK, DIM)))
    w = [quantize(rng.normal(0, 0.12, (DIM, DIM))) for _ in range(3)]
    hw, fl = attention_hw(x, *w), attention_float(x, *w)
    err = np.abs(dequantize(hw["o"]) - fl["o"]) * (1 << FRAC)
    print(f"max |O_hw - O_float| = {err.max():.2f} LSB (1 LSB = 2^-12)")
    print(f"P row sums (Q1.15): min {hw['p'].sum(-1).min()}  max {hw['p'].sum(-1).max()}  (ideal 32768)")
