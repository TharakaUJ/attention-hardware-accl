"""
Generate a memory image that computes one real 4x4 tile of Q = X Wq^T on the accelerator.

    python3 model/gen_tile_test.py      -> hardware/tb/vectors/tile_q/{mem,expected}.hex

The tile is Q[0:4, 0:4] of case 0 (trained weights). Its 64-long dot products are done as
16 GEMMs of K = 4, accumulated, then REQUANT to int8 (see attn_int8.py).

Tile layout (what the GEMM computes, see tb_accelerator.sv dot()):
    C[r][c] = sum_k A[r][k] * B[k][c]
    one tile = 4 words, word r = row r, element c in bits [8c +: 8]
For Q = X Wq^T:  A = block of X,  B = block of Wq^T  (B[k][c] = Wq[c][k]).

Memory map (32-bit word addresses):
    0x000  program, blocks of 32 words (16 instructions = the instruction buffer)
    0x100  A tiles  (16 x 4 words, k-block kb at 0x100 + 4 kb)
    0x200  B tiles  (16 x 4 words)
    0x300  C  (int32 accumulators, 16 words)   written by STORE
    0x340  Q  (int8 tile, 4 words)             written by STORE_Q
Instruction format: see hardware/rtl/controller/controller.sv.
"""

import os

import numpy as np

import attn_int8 as A

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hardware", "tb", "vectors", "tile_q")
MEM_WORDS = 0x400
PROG, A_BASE, B_BASE, C_BASE, Q_BASE = 0x000, 0x100, 0x200, 0x300, 0x340
BLOCK_WORDS = 32                         # INST_BUFFER_SIZE of the accelerator
OP_HALT, OP_LOAD_ACT, OP_LOAD_WGT, OP_GEMM, OP_STORE, OP_FETCH, OP_REQUANT, OP_STORE_Q = range(8)
T = 4                                    # tile size


def pack_tile(t):
    """4x4 int8 tile -> 4 words, word r = row r, element c in byte c."""
    words = []
    for row in t:
        w = 0
        for c, v in enumerate(row):
            w |= (int(v) & 0xFF) << (8 * c)
        words.append(w)
    return words


def inst(op, word1=0, acc=0, length=0, low=0):
    """One instruction = 2 words. word1 is usually a byte address."""
    return [(op << 28) | (acc << 27) | low | length, word1 & 0xFFFFFFFF]


def split_blocks(body):
    """Split instructions into 16-instruction blocks, each ending in FETCH of the next."""
    per_block = BLOCK_WORDS // 2 - 1              # leave room for the FETCH
    blocks = [body[i:i + per_block] for i in range(0, len(body), per_block)]
    words = []
    for n, blk in enumerate(blocks):
        start = PROG + n * BLOCK_WORDS
        assert len(words) == start - PROG
        for i in blk:
            words += i
        if n + 1 < len(blocks):
            nxt = blocks[n + 1]
            words += inst(OP_FETCH, 4 * (start + BLOCK_WORDS), length=2 * len(nxt) + 2 * (n + 2 < len(blocks)))
        words += [0] * (start + BLOCK_WORDS - PROG - len(words))   # pad (0 = HALT, never reached)
    return words, len(blocks)


def main():
    w = A.load_weights()
    cases = [A.load_case(n) for n in range(A.N_CASES)]
    sc = A.calibrate(w, [c[0] for c in cases], [c[1] for c in cases])

    x, _ = cases[0]
    t = A.attention_int8(x, w, sc)
    xq = t["x"]
    wq = A.to_int8(w["q"], sc["wq"])
    mult, shift = A.requant_params(sc["x"] * sc["wq"] / sc["q"])

    mem = [0] * MEM_WORDS
    body = []
    for kb in range(A.DIM // T):
        k = slice(kb * T, kb * T + T)
        a_tile = xq[0:T, k]                       # X rows 0..3, k block
        b_tile = wq[0:T, k].T                     # B[k][c] = Wq[c][k]
        mem[A_BASE + 4 * kb: A_BASE + 4 * kb + 4] = pack_tile(a_tile)
        mem[B_BASE + 4 * kb: B_BASE + 4 * kb + 4] = pack_tile(b_tile)
        body += [inst(OP_LOAD_ACT, 4 * (A_BASE + 4 * kb)),
                 inst(OP_LOAD_WGT, 4 * (B_BASE + 4 * kb)),
                 inst(OP_GEMM, acc=int(kb > 0))]
    body += [inst(OP_STORE, 4 * C_BASE),
             inst(OP_REQUANT, mult, low=shift),        # zero_point 0, no relu
             inst(OP_STORE_Q, 4 * Q_BASE),
             inst(OP_HALT)]
    prog, n_blocks = split_blocks(body)
    assert len(prog) <= A_BASE - PROG
    mem[PROG:PROG + len(prog)] = prog

    # expected results, straight from the reference model
    acc = A.gemm(xq[0:T], wq[0:T])                # int32 tile before REQUANT
    q = t["q"][0:T, 0:T]
    assert (A.requant(acc, mult, shift) == q).all()
    expected = [int(v) & 0xFFFFFFFF for v in acc.flatten()] + pack_tile(q)

    os.makedirs(OUT, exist_ok=True)
    for name, words in (("mem.hex", mem), ("expected.hex", expected)):
        with open(os.path.join(OUT, name), "w") as f:
            f.writelines(f"{v:08x}\n" for v in words)

    first_len = min(BLOCK_WORDS, len(prog))
    print(f"{len(body)} instructions in {n_blocks} blocks; first block {first_len} words")
    print(f"REQUANT multiplier {mult} shift {shift}")
    print("expected Q tile:\n", q)


if __name__ == "__main__":
    main()
