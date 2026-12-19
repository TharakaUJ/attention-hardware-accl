"""
Memory image for the full attention on a 16 x 16 accelerator (simulation: tb_attn16).

    python3 model/gen_attn16.py   -> hardware/tb/vectors/attn16/{mem,expected}.hex

One program does everything, the same way the C driver (sw/attention) builds it:
    Q   = X Wq^T      A = X,   B = Wq                -> int8 tiles
    K^T = Wk X^T      A = Wk,  B = X                 -> int8 tiles
    V   = X Wv^T      A = X,   B = Wv                -> int8 tiles
    S   = Q K^T       A = Q tiles, B = K^T tiles read as the transposed grid -> int32 tile
    P   = softmax(S)  one row at a time (LOAD_SM 16 words, SOFTMAX, STORE_P 4 words)
    O   = P V         A = P tile,  B = V tiles read as the transposed grid   -> int8 tiles
expected.hex is the whole memory after the run (inputs and program unchanged, results
written), so any stray write is caught too.

Tiles (T = 16), row-major inside a tile:
    int8 tile  = 256 bytes = 64 words, byte r * 16 + c   (LOAD_ACT, LOAD_WGT, STORE_Q)
    int32 tile = 256 words, word r * 16 + c               (STORE)
    B tile (j, kb) of out = A . B^T holds Bt[k][c] = b[16 j + c][16 kb + k]
A grid of tiles: tile (r, c) at base + r * row_step + c * col_step (words).
"""

import os

import numpy as np

import attn_int8 as A

HW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hardware")
OUT = os.path.join(HW, "tb", "vectors", "attn16")
T = 16
TW = T * T // 4                          # words per int8 tile
TW32 = T * T                             # words per int32 tile
MEM_WORDS = 8192
BLOCK_WORDS = 32
OP_HALT, OP_LOAD_ACT, OP_LOAD_WGT, OP_GEMM, OP_STORE, OP_FETCH, OP_REQUANT, OP_STORE_Q, \
    OP_LOAD_SM, OP_SOFTMAX, OP_STORE_P = range(11)

N, D = A.N_TOK, A.DIM
NT, DT = N // T, D // T                  # 1, 4 tiles


def words_i8(m):
    """int8 values (row-major tile) -> words, 4 per word, first in the low byte"""
    b = [int(v) & 0xFF for v in np.asarray(m).flatten()]
    return [b[i] | b[i + 1] << 8 | b[i + 2] << 16 | b[i + 3] << 24 for i in range(0, len(b), 4)]


class Grid:
    def __init__(self, base, row_step, col_step):
        self.base, self.row_step, self.col_step = base, row_step, col_step

    def tile(self, r, c):
        return self.base + r * self.row_step + c * self.col_step

    def swapped(self):
        return Grid(self.base, self.col_step, self.row_step)


def pack_a(mem, m, g):
    for i in range(m.shape[0] // T):
        for kb in range(m.shape[1] // T):
            w = g.tile(i, kb)
            mem[w:w + TW] = words_i8(m[T * i:T * i + T, T * kb:T * kb + T])


def pack_b(mem, b, g):
    for j in range(b.shape[0] // T):
        for kb in range(b.shape[1] // T):
            w = g.tile(j, kb)
            mem[w:w + TW] = words_i8(b[T * j:T * j + T, T * kb:T * kb + T].T)


def put_out_i8(mem, m, g):
    for i in range(m.shape[0] // T):
        for j in range(m.shape[1] // T):
            w = g.tile(i, j)
            mem[w:w + TW] = words_i8(m[T * i:T * i + T, T * j:T * j + T])


def put_out_i32(mem, m, g):
    for i in range(m.shape[0] // T):
        for j in range(m.shape[1] // T):
            w = g.tile(i, j)
            mem[w:w + TW32] = [int(v) & 0xFFFFFFFF for v in m[T * i:T * i + T, T * j:T * j + T].flatten()]


def inst(op, word1=0, flag=0, low=0):
    return [(op << 28) | (flag << 27) | low, word1 & 0xFFFFFFFF]


def gemm(a, b, out, mt, kt, nt, requant, mult=0, shift=0):
    """Instructions for out = A . B^T (same order as acc_build_gemm in acc.c)"""
    body = []
    for i in range(mt):
        for j in range(nt):
            for kb in range(kt):
                body += [inst(OP_LOAD_ACT, 4 * a.tile(i, kb)),
                         inst(OP_LOAD_WGT, 4 * b.tile(j, kb)),
                         inst(OP_GEMM, flag=int(kb > 0))]
            if requant:
                body += [inst(OP_REQUANT, mult, low=shift), inst(OP_STORE_Q, 4 * out.tile(i, j))]
            else:
                body += [inst(OP_STORE, 4 * out.tile(i, j))]
    return body


def softmax(s, p, rows, mult, shift):
    """One row per SOFTMAX: a row of S is 16 contiguous words, a row of P 4 words"""
    body = []
    for r in range(rows):
        body += [inst(OP_LOAD_SM, 4 * (s.tile(r // T, 0) + (r % T) * T)),
                 inst(OP_SOFTMAX, mult, low=shift),
                 inst(OP_STORE_P, 4 * (p.tile(r // T, 0) + (r % T) * T // 4))]
    return body


def link(body, base):
    """Blocks of 15 instructions + FETCH of the next block. Returns words, first length."""
    per = BLOCK_WORDS // 2 - 1
    blocks = [body[i:i + per] for i in range(0, len(body), per)]
    words = []
    for n, blk in enumerate(blocks):
        for i in blk:
            words += i
        if n + 1 < len(blocks):
            nxt_len = BLOCK_WORDS if n + 2 < len(blocks) else 2 * len(blocks[n + 1])
            words += inst(OP_FETCH, 4 * (base + (n + 1) * BLOCK_WORDS), low=nxt_len)
    first = BLOCK_WORDS if len(blocks) > 1 else 2 * len(blocks[0])
    return words, first


def main():
    w = A.load_weights()
    cases = [A.load_case(n) for n in range(A.N_CASES)]
    sc = A.calibrate(w, [c[0] for c in cases], [c[1] for c in cases])
    x, _ = cases[0]
    t = A.attention_int8(x, w, sc)
    wq = {n: A.to_int8(w[n], sc["w" + n]) for n in "qkv"}
    rq = {n: A.requant_params(sc["x"] * sc["w" + n] / sc[n]) for n in "qkv"}
    rq["o"] = A.requant_params(sc["v"] / A.P_LEVELS / sc["o"])
    sm = A.softmax_params(sc["q"] * sc["k"] / 8)

    # memory map (words): the program first, then the tile grids
    alloc = [0x400]
    def grid(n_rows, n_cols, tile_words):
        g = Grid(alloc[0], n_cols * tile_words, tile_words)
        alloc[0] += n_rows * n_cols * tile_words
        return g
    X_A, X_B = grid(NT, DT, TW), grid(NT, DT, TW)
    WQ_B, WK_A, WV_B = grid(DT, DT, TW), grid(DT, DT, TW), grid(DT, DT, TW)
    Q_T, KT_T, V_T = grid(NT, DT, TW), grid(DT, NT, TW), grid(NT, DT, TW)
    S_T, P_A, O_T = grid(NT, NT, TW32), grid(NT, NT, TW), grid(NT, DT, TW)
    assert alloc[0] <= MEM_WORDS

    body = []
    body += gemm(X_A, WQ_B, Q_T, NT, DT, DT, 1, *rq["q"])
    body += gemm(WK_A, X_B, KT_T, DT, DT, NT, 1, *rq["k"])
    body += gemm(X_A, WV_B, V_T, NT, DT, DT, 1, *rq["v"])
    body += gemm(Q_T, KT_T.swapped(), S_T, NT, DT, NT, 0)
    body += softmax(S_T, P_A, N, *sm)
    body += gemm(P_A, V_T.swapped(), O_T, NT, NT, DT, 1, *rq["o"])
    body += [inst(OP_HALT)]
    prog, first = link(body, 0)
    assert len(prog) <= 0x400

    mem = [0xDEAD0000 + i for i in range(MEM_WORDS)]          # recognisable fill
    mem[0:len(prog)] = prog
    pack_a(mem, t["x"], X_A)
    pack_b(mem, t["x"], X_B)
    pack_b(mem, wq["q"], WQ_B)
    pack_a(mem, wq["k"], WK_A)
    pack_b(mem, wq["v"], WV_B)

    exp = list(mem)
    put_out_i8(exp, t["q"], Q_T)
    put_out_i8(exp, t["k"].T, KT_T)
    put_out_i8(exp, t["v"], V_T)
    put_out_i32(exp, t["s"], S_T)
    put_out_i8(exp, t["p"], P_A)
    put_out_i8(exp, t["o"], O_T)

    os.makedirs(OUT, exist_ok=True)
    for name, words in (("mem.hex", mem), ("expected.hex", exp)):
        with open(os.path.join(OUT, name), "w") as f:
            f.writelines(f"{v:08x}\n" for v in words)
    with open(os.path.join(OUT, "info.txt"), "w") as f:
        f.write(f"first_block_len {first}\n")
        for n, g in (("Q", Q_T), ("KT", KT_T), ("V", V_T), ("S", S_T), ("P", P_A), ("O", O_T)):
            f.write(f"{n} 0x{g.base:04x}\n")
    print(f"{len(body)} instructions, {len(prog)} program words, first block {first} words, "
          f"data up to word 0x{alloc[0]:04x}")


if __name__ == "__main__":
    main()
