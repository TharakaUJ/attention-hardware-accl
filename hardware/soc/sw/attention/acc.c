// Driver for the GEMM accelerator, see acc.h.
//
// acc_gemm does three things:
//   1. pack   A and B into 4x4 tiles, one tile = 4 consecutive words (what LOAD_* reads)
//   2. build  the accelerator program: per output tile, K/4 x (LOAD_ACT, LOAD_WGT, GEMM),
//             then REQUANT + STORE_Q (int8) or STORE (int32); split into 32-word blocks
//             chained with FETCH (the instruction buffer holds 16 instructions)
//   3. run    it, wait for done, unpack the output tiles into a row-major matrix
#include <stdint.h>

#include "system.h"
#include "acc.h"
#include "cycles.h"

// ---------------- accelerator registers (hardware/rtl/axi/axi4_lite_slave.sv) ----------------
#define ACC_REG(off)   (*(volatile uint32_t *)(ACC_BASE + (off)))
#define ACC_CTRL       ACC_REG(0x00)   // bit 0: start
#define ACC_STATUS     ACC_REG(0x04)   // bit 0 busy, bit 1 done, bit 2 error (sticky until start)
#define ACC_INST_ADDR  ACC_REG(0x08)   // byte address of the first program block
#define ACC_INST_LEN   ACC_REG(0x0C)   // its length in words

// ---------------- instructions (hardware/rtl/controller/controller.sv) ----------------
// word0: [31:28] opcode, [27] acc flag, low bits: FETCH length / REQUANT shift
// word1: byte address, or the REQUANT multiplier
enum { OP_HALT, OP_LOAD_ACT, OP_LOAD_WGT, OP_GEMM, OP_STORE, OP_FETCH, OP_REQUANT, OP_STORE_Q };

#define T            4                       // tile size (systolic array 4x4)
#define BLOCK_WORDS  32                      // the accelerator's instruction buffer
#define BLOCK_INSTS  (BLOCK_WORDS / 2 - 1)   // instructions per block, + 1 FETCH

// Worst case: every output tile has K/4 x 3 + 2 instructions, then one HALT
#define MAX_INSTS   ((ACC_MAX_M / T) * (ACC_MAX_N / T) * (3 * ACC_MAX_K / T + 2) + 1)
#define MAX_BLOCKS  ((MAX_INSTS + BLOCK_INSTS - 1) / BLOCK_INSTS)

uint32_t acc_n_insts, acc_n_blocks, acc_n_polls;
uint32_t acc_cyc_pack, acc_cyc_build, acc_cyc_run, acc_cyc_unpack;

// Buffers the accelerator reads and writes (it sees the RAM at the same addresses)
static uint32_t prog[MAX_BLOCKS][BLOCK_WORDS];
static uint32_t a_tiles[(ACC_MAX_M / T) * (ACC_MAX_K / T)][T];
static uint32_t b_tiles[(ACC_MAX_N / T) * (ACC_MAX_K / T)][T];
static uint32_t out_tiles[(ACC_MAX_M / T) * (ACC_MAX_N / T)][T * T];  // STORE_Q uses 4 words

static uint32_t addr(const void *p) { return (uint32_t)(uintptr_t)p; }

// Make sure every memory access before this point is done before any after it, both for
// the compiler (it must not keep buffer values in registers across the accelerator run)
// and for the CPU (stores reach the RAM before the start register is written).
static inline void barrier(void) { __asm__ volatile("fence" ::: "memory"); }

// ---------------- 1. pack ----------------
// Tile word r holds row r, element c in bits [8c +: 8].
static uint32_t pack4(int8_t e0, int8_t e1, int8_t e2, int8_t e3)
{
    return (uint32_t)(uint8_t)e0 | (uint32_t)(uint8_t)e1 << 8 |
           (uint32_t)(uint8_t)e2 << 16 | (uint32_t)(uint8_t)e3 << 24;
}

// The GEMM computes C[r][c] = sum_k At[r][k] * Bt[k][c]. For out = A . B^T:
//   A tile (i, kb):  At[r][k] = a[4i + r][4kb + k]         (a block of A as it is)
//   B tile (j, kb):  Bt[k][c] = b[4j + c][4kb + k]         (a block of B, transposed)
static void pack(const int8_t *a, const int8_t *b, int m, int k, int n)
{
    int kbs = k / T;
    for (int i = 0; i < m / T; i++)
        for (int kb = 0; kb < kbs; kb++)
            for (int r = 0; r < T; r++) {
                const int8_t *row = &a[(T * i + r) * k + T * kb];
                a_tiles[i * kbs + kb][r] = pack4(row[0], row[1], row[2], row[3]);
            }
    for (int j = 0; j < n / T; j++)
        for (int kb = 0; kb < kbs; kb++)
            for (int r = 0; r < T; r++) {
                const int8_t *col = &b[T * j * k + T * kb + r];     // b[4j + c][4kb + r]
                b_tiles[j * kbs + kb][r] = pack4(col[0], col[k], col[2 * k], col[3 * k]);
            }
}

// ---------------- 2. build the program ----------------
static uint32_t cur_block, cur_slot;    // where the next instruction goes

static void emit(uint32_t op, uint32_t flag27, uint32_t low, uint32_t w1)
{
    if (cur_slot == BLOCK_INSTS) {
        // block full: its last slot becomes a FETCH of the next block. The length of the
        // next block is not known yet; finish_program() fills it in.
        uint32_t *f = &prog[cur_block][2 * BLOCK_INSTS];
        f[0] = (uint32_t)OP_FETCH << 28;
        f[1] = addr(prog[cur_block + 1]);
        cur_block++;
        cur_slot = 0;
    }
    uint32_t *w = &prog[cur_block][2 * cur_slot];
    w[0] = op << 28 | flag27 << 27 | low;
    w[1] = w1;
    cur_slot++;
    acc_n_insts++;
}

// Fill in the FETCH lengths. Every block but the last is full: 15 instructions + FETCH
// = 32 words. The last has cur_slot instructions and no FETCH. Returns the length of
// the first block (for INST_LEN).
static uint32_t finish_program(void)
{
    uint32_t last_len = 2 * cur_slot;
    for (uint32_t b = 0; b < cur_block; b++)
        prog[b][2 * BLOCK_INSTS] |= (b + 1 == cur_block) ? last_len : BLOCK_WORDS;
    acc_n_blocks = cur_block + 1;
    return cur_block == 0 ? last_len : BLOCK_WORDS;
}

static uint32_t build(int m, int k, int n, int requant, uint32_t mult, int shift)
{
    int kbs = k / T;
    cur_block = cur_slot = 0;
    acc_n_insts = 0;
    for (int i = 0; i < m / T; i++)
        for (int j = 0; j < n / T; j++) {
            for (int kb = 0; kb < kbs; kb++) {
                emit(OP_LOAD_ACT, 0, 0, addr(a_tiles[i * kbs + kb]));
                emit(OP_LOAD_WGT, 0, 0, addr(b_tiles[j * kbs + kb]));
                emit(OP_GEMM, kb > 0, 0, 0);                 // kb > 0: accumulate
            }
            uint32_t *out = out_tiles[i * (n / T) + j];
            if (requant) {
                emit(OP_REQUANT, 0, (uint32_t)shift, mult);  // zero point 0, no ReLU
                emit(OP_STORE_Q, 0, 0, addr(out));
            } else {
                emit(OP_STORE, 0, 0, addr(out));
            }
        }
    emit(OP_HALT, 0, 0, 0);
    return finish_program();
}

// ---------------- 3. run ----------------
static int run(uint32_t first_len)
{
    barrier();
    ACC_INST_ADDR = addr(prog[0]);
    ACC_INST_LEN  = first_len;
    ACC_CTRL      = 1;
    uint32_t status;
    acc_n_polls = 0;
    do {
        status = ACC_STATUS;
        acc_n_polls++;
    } while (!(status & 2) && acc_n_polls < 50000000);
    barrier();
    return (status & 2) && !(status & 4) ? 0 : -1;
}

int acc_gemm(const int8_t *a, const int8_t *b, int m, int k, int n,
             uint32_t mult, int shift, int8_t *out_i8, int32_t *out_i32)
{
    if (m <= 0 || k <= 0 || n <= 0 || m % T || k % T || n % T ||
        m > ACC_MAX_M || k > ACC_MAX_K || n > ACC_MAX_N || shift < 0 || shift > 62)
        return -1;

    uint32_t t0 = cycles();
    pack(a, b, m, k, n);
    uint32_t t1 = cycles();
    uint32_t first_len = build(m, k, n, out_i8 != 0, mult, shift);
    uint32_t t2 = cycles();
    int err = run(first_len);
    uint32_t t3 = cycles();
    acc_cyc_pack  = t1 - t0;
    acc_cyc_build = t2 - t1;
    acc_cyc_run   = t3 - t2;
    if (err)
        return -1;

    // unpack: output tile (i, j) word r = row r (int8 bytes), or 16 int32 words row by row
    for (int i = 0; i < m / T; i++)
        for (int j = 0; j < n / T; j++) {
            const uint32_t *t = out_tiles[i * (n / T) + j];
            for (int r = 0; r < T; r++)
                for (int c = 0; c < T; c++) {
                    int idx = (T * i + r) * n + T * j + c;
                    if (out_i8) out_i8[idx]  = (int8_t)(t[r] >> (8 * c));
                    else        out_i32[idx] = (int32_t)t[T * r + c];
                }
        }
    acc_cyc_unpack = cycles() - t3;
    return 0;
}
