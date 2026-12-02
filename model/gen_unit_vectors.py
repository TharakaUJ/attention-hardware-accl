"""
Generate the randomized unit / system test vectors for the testbenches (numpy only).

    python model/gen_unit_vectors.py --out build/vec

    exp_all.hex        65536 lines: expected exp unit output for every possible input d
    div.txt            "num den quo" per line (decimal): divider test pairs
    mm/                matrix-multiply engine cases:  params.txt + case<n>_in.hex / case<n>_out.hex
    smx/               softmax unit cases:            params.txt + case<n>_in.hex / case<n>_out.hex
    sys/case<n>/       whole-accelerator cases:       wq wk wv x golden (random weights and inputs)

The mm/smx *_in/_out files are complete accelerator memory images (NWORDS*16 int16 values, one
per line) so the testbenches also catch stray writes outside the result region.
Everything is seeded, so the vectors are identical on every run.
"""

import argparse
import os

import numpy as np

import attn_ref as R

NWORDS = 1104
W_S = 1024
SEED = 20241202


def write_hex(path, arr, digits=4):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    mask = (1 << (4 * digits)) - 1
    with open(path, "w") as f:
        for v in np.asarray(arr).astype(np.int64).flatten():
            f.write(f"{int(v) & mask:0{digits}x}\n")


def rand_block(rng, n, kind):
    """n random int16 values; `kind` picks the distribution (full range, small, tiny, zero, extremes)."""
    if kind == "full":
        v = rng.integers(-32768, 32768, n)
    elif kind == "small":
        v = np.clip(np.rint(rng.normal(0, 1500, n)), -32768, 32767)
    elif kind == "tiny":
        v = rng.integers(-16, 17, n)
    elif kind == "zero":
        v = np.zeros(n)
    else:  # "extreme": only the corner values and zero
        v = rng.choice([-32768, 32767, 0, -1, 1], n)
    return v.astype(np.int64)


# ---------------------------------------------------------------------------- exp / divider
def gen_exp(out):
    write_hex(f"{out}/exp_all.hex", R.exp_q15(np.arange(65536)))


def gen_div(out, rng):
    pairs = []
    for den in (32768, 32769, 65535, 131072, 524288, 300001, 32768 * 3):   # den range 2^15 .. 2^19
        for num in (0, 1, den // 2, den - 1, den, min(den, 32768), 32767):
            pairs.append((min(num, den, 32768), den))
    while len(pairs) < 3000:
        den = int(rng.integers(32768, 524289))
        pairs.append((int(rng.integers(0, min(den, 32768) + 1)), den))
    with open(f"{out}/div.txt", "w") as f:
        for num, den in pairs:
            f.write(f"{num} {den} {(num << R.P_FRAC) // den}\n")


# ---------------------------------------------------------------------------- matrix engine
def mm_apply(mem, p):
    """Expected memory image after the engine job p = (a, b, c, rows, cols, ksh, csh, shift)."""
    ba, bb, bc, rows, cols, ksh, csh, shift = p
    k, rc = 16 << ksh, 16 << csh
    a = mem[ba * 16: ba * 16 + rows * k].reshape(rows, k)
    b = mem[bb * 16: bb * 16 + cols * k].reshape(cols, k)
    out = mem.copy()
    out[bc * 16: bc * 16 + rows * rc].reshape(rows, rc)[:, :cols] = R.matmul_nt(a, b, shift)
    return out


def place(rng, sizes):
    """Random non-overlapping word offsets for regions of the given sizes, or None if they do not fit."""
    free = NWORDS - sum(sizes)
    if free < 0:
        return None
    order = rng.permutation(len(sizes))                      # random order in memory
    gaps = rng.multinomial(free, [1.0 / (len(sizes) + 1)] * (len(sizes) + 1))
    offs, pos = [0] * len(sizes), 0
    for n, idx in enumerate(order):
        pos += int(gaps[n])
        offs[idx] = pos
        pos += sizes[idx]
    return offs


def gen_mm(out, rng, n_random=14):
    cases = [  # the five real accelerator phases first (rows, cols, ksh, csh, shift)
        (16, 64, 2, 2, 12), (64, 16, 2, 0, 12), (16, 16, 2, 0, 15), (16, 64, 0, 2, 15),
        (1, 1, 0, 0, 1), (64, 64, 3, 2, 31),
    ]
    while len(cases) < 6 + n_random:
        ksh, csh = int(rng.integers(0, 4)), int(rng.integers(0, 4))
        cases.append((int(rng.integers(1, 65)), int(rng.integers(1, min(64, 16 << csh) + 1)),
                      ksh, csh, int(rng.integers(1, 32))))
    kinds = ["full", "small", "tiny", "extreme", "zero"]
    lines = []
    for n, (rows, cols, ksh, csh, shift) in enumerate(cases):
        offs = None
        while offs is None:
            sizes = [rows << ksh, cols << ksh, rows << csh]
            offs = place(rng, sizes)
            if offs is None:
                rows, cols = max(1, rows // 2), max(1, cols // 2)
                cols = min(cols, 16 << csh)
        p = (offs[0], offs[1], offs[2], rows, cols, ksh, csh, shift)
        mem = rand_block(rng, NWORDS * 16, "small")                     # background: unrelated data
        if n >= 4:
            ka, kb = rng.choice(kinds[:4]), rng.choice(kinds[:4])
        else:
            ka = kb = "small" if n % 2 else "full"
        for base, count, kind in ((p[0], rows << ksh, ka), (p[1], cols << ksh, kb)):
            mem[base * 16: (base + count) * 16] = rand_block(rng, count * 16, kind)
        write_hex(f"{out}/mm/case{n}_in.hex", mem)
        write_hex(f"{out}/mm/case{n}_out.hex", mm_apply(mem, p))
        lines.append(" ".join(str(v) for v in p))
    with open(f"{out}/mm/params.txt", "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------- softmax unit
def softmax_rows(rng, n):
    rows = []
    for _ in range(n):
        kind = rng.choice(["wide", "narrow", "equal", "onehot", "pair", "extreme", "tiny", "scores"])
        if kind == "wide":
            r = rng.integers(-32768, 32768, 16)
        elif kind == "narrow":
            r = np.clip(np.rint(rng.normal(0, 1500, 16)), -32768, 32767)
        elif kind == "equal":
            r = np.full(16, rng.integers(-32768, 32768))
        elif kind == "onehot":
            r = rng.integers(-32768, -20000, 16)
            r[rng.integers(0, 16)] = 32767
        elif kind == "pair":
            r = np.clip(np.rint(rng.normal(0, 3000, 16)), -30000, 30000)
            i, j = rng.choice(16, 2, replace=False)
            r[i] = r[j] = r.max() + 100
        elif kind == "extreme":
            r = rng.choice([-32768, 32767], 16)
        elif kind == "tiny":
            r = rng.integers(-3, 4, 16)
        else:  # realistic scores: |s| < 3 in Q4.12
            r = np.rint(rng.normal(0, 3000, 16))
        rows.append(np.clip(r, -32768, 32767).astype(np.int64))
    return np.array(rows)


def gen_smx(out, rng, n_cases=6):
    lines = []
    for n in range(n_cases):
        rows = 16 if n < 2 else int(rng.integers(1, 17))
        base = W_S if n == 0 else int(rng.integers(0, NWORDS - rows + 1))
        mem = rand_block(rng, NWORDS * 16, "small")
        s = softmax_rows(rng, rows)
        mem[base * 16: (base + rows) * 16] = s.ravel()
        exp = mem.copy()
        exp[base * 16: (base + rows) * 16] = R.softmax_q15(s).ravel()
        write_hex(f"{out}/smx/case{n}_in.hex", mem)
        write_hex(f"{out}/smx/case{n}_out.hex", exp)
        lines.append(f"{base} {rows}")
    with open(f"{out}/smx/params.txt", "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------- whole accelerator
def gen_sys(out, rng):
    specs = [  # (x sigma, w sigma): realistic, wider, and degenerate inputs
        (0.8, 0.12), (0.8, 0.12), (1.0, 0.15), (0.5, 0.2), (1.5, 0.35), (2.5, 0.8), (0.0, 0.12), (-1, 0.12)]
    for n, (xs, ws) in enumerate(specs):
        if xs < 0:      # constant token rows: every token identical -> uniform attention
            x = np.tile(R.quantize(rng.normal(0, 0.8, (1, R.DIM))), (R.N_TOK, 1))
        else:
            x = R.quantize(rng.normal(0, xs, (R.N_TOK, R.DIM)))
        w = [R.quantize(rng.normal(0, ws, (R.DIM, R.DIM))) for _ in range(3)]
        hw = R.attention_hw(x, *w)
        d = f"{out}/sys/case{n}"
        for name, arr in (("wq", w[0]), ("wk", w[1]), ("wv", w[2]), ("x", x), ("golden", hw["o"])):
            write_hex(f"{d}/{name}.hex", arr)
    with open(f"{out}/sys/ncases.txt", "w") as f:
        f.write(f"{len(specs)}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="vec")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    os.makedirs(args.out, exist_ok=True)
    gen_exp(args.out)
    gen_div(args.out, rng)
    gen_mm(args.out, rng)
    gen_smx(args.out, rng)
    gen_sys(args.out, rng)
    print(f"vectors written to {args.out}")


if __name__ == "__main__":
    main()
