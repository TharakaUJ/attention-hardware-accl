// Driver for the GEMM accelerator, see acc.h.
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

#define T ACC_T

uint32_t acc_n_insts, acc_n_blocks, acc_n_polls;
uint32_t acc_cyc_pack, acc_cyc_build, acc_cyc_run, acc_cyc_unpack;

static uint32_t addr(const void *p) { return (uint32_t)(uintptr_t)p; }

static uint32_t *tile(acc_tiles_t t, int r, int c)
{
    return t.base + r * t.row_step + c * t.col_step;
}

// Make sure every memory access before this point is done before any after it, both for
// the compiler (it must not keep buffer values in registers across the accelerator run)
// and for the CPU (stores reach the RAM before the start register is written).
static inline void barrier(void) { __asm__ volatile("fence" ::: "memory"); }

// ---------------- pack / unpack ----------------
static uint32_t pack4(int8_t e0, int8_t e1, int8_t e2, int8_t e3)
{
    return (uint32_t)(uint8_t)e0 | (uint32_t)(uint8_t)e1 << 8 |
           (uint32_t)(uint8_t)e2 << 16 | (uint32_t)(uint8_t)e3 << 24;
}

// The GEMM computes C[r][c] = sum_k At[r][k] * Bt[k][c]. For out = A . B^T:
//   A tile (i, kb):  At[r][k] = a[4i + r][4kb + k]         (a block of A as it is)
//   B tile (j, kb):  Bt[k][c] = b[4j + c][4kb + k]         (a block of B, transposed)
void acc_pack_a(const int8_t *a, int m, int k, acc_tiles_t t)
{
    for (int i = 0; i < m / T; i++)
        for (int kb = 0; kb < k / T; kb++) {
            uint32_t *w = tile(t, i, kb);
            for (int r = 0; r < T; r++) {
                const int8_t *row = &a[(T * i + r) * k + T * kb];
                w[r] = pack4(row[0], row[1], row[2], row[3]);
            }
        }
}

void acc_pack_b(const int8_t *b, int n, int k, acc_tiles_t t)
{
    for (int j = 0; j < n / T; j++)
        for (int kb = 0; kb < k / T; kb++) {
            uint32_t *w = tile(t, j, kb);
            for (int r = 0; r < T; r++) {
                const int8_t *col = &b[T * j * k + T * kb + r];     // b[4j + c][4kb + r]
                w[r] = pack4(col[0], col[k], col[2 * k], col[3 * k]);
            }
        }
}

void acc_unpack_i8(acc_tiles_t t, int m, int n, int8_t *out)
{
    for (int i = 0; i < m / T; i++)
        for (int j = 0; j < n / T; j++) {
            const uint32_t *w = tile(t, i, j);
            for (int r = 0; r < T; r++)
                for (int c = 0; c < T; c++)
                    out[(T * i + r) * n + T * j + c] = (int8_t)(w[r] >> (8 * c));
        }
}

void acc_unpack_i32(acc_tiles_t t, int m, int n, int32_t *out)
{
    for (int i = 0; i < m / T; i++)
        for (int j = 0; j < n / T; j++) {
            const uint32_t *w = tile(t, i, j);
            for (int r = 0; r < T; r++)
                for (int c = 0; c < T; c++)
                    out[(T * i + r) * n + T * j + c] = (int32_t)w[T * r + c];
        }
}

// ---------------- build ----------------
static acc_prog_t *cur;                 // program being written
static uint32_t cur_block, cur_slot;    // where the next instruction goes
static int overflow;

static void emit(uint32_t op, uint32_t flag27, uint32_t low, uint32_t w1)
{
    if (cur_slot == ACC_BLOCK_INSTS) {
        // block full: its last slot becomes a FETCH of the next block. The length of the
        // next block is not known yet; finish_program() fills it in.
        if (cur_block + 1 >= cur->max_blocks) { overflow = 1; return; }
        uint32_t *f = &cur->blocks[cur_block][2 * ACC_BLOCK_INSTS];
        f[0] = (uint32_t)OP_FETCH << 28;
        f[1] = addr(cur->blocks[cur_block + 1]);
        cur_block++;
        cur_slot = 0;
    }
    uint32_t *w = &cur->blocks[cur_block][2 * cur_slot];
    w[0] = op << 28 | flag27 << 27 | low;
    w[1] = w1;
    cur_slot++;
    cur->n_insts++;
}

// Fill in the FETCH lengths. Every block but the last is full: 15 instructions + FETCH
// = 32 words. The last has cur_slot instructions and no FETCH.
static void finish_program(void)
{
    uint32_t last_len = 2 * cur_slot;
    for (uint32_t b = 0; b < cur_block; b++)
        cur->blocks[b][2 * ACC_BLOCK_INSTS] |= (b + 1 == cur_block) ? last_len : ACC_BLOCK_WORDS;
    cur->n_blocks  = cur_block + 1;
    cur->first_len = cur_block == 0 ? last_len : ACC_BLOCK_WORDS;
}

int acc_build_gemm(acc_prog_t *prog, acc_tiles_t a, acc_tiles_t b, acc_tiles_t out,
                   int mt, int kt, int nt, int requant, uint32_t mult, int shift)
{
    if (shift < 0 || shift > 62 || prog->max_blocks == 0) return -1;
    cur = prog;
    cur_block = cur_slot = 0;
    overflow = 0;
    prog->n_insts = 0;
    for (int i = 0; i < mt; i++)
        for (int j = 0; j < nt; j++) {
            for (int kb = 0; kb < kt; kb++) {
                emit(OP_LOAD_ACT, 0, 0, addr(tile(a, i, kb)));
                emit(OP_LOAD_WGT, 0, 0, addr(tile(b, j, kb)));
                emit(OP_GEMM, kb > 0, 0, 0);                 // kb > 0: accumulate
            }
            if (requant) {
                emit(OP_REQUANT, 0, (uint32_t)shift, mult);  // zero point 0, no ReLU
                emit(OP_STORE_Q, 0, 0, addr(tile(out, i, j)));
            } else {
                emit(OP_STORE, 0, 0, addr(tile(out, i, j)));
            }
        }
    emit(OP_HALT, 0, 0, 0);
    if (overflow) return -1;
    finish_program();
    return 0;
}

// ---------------- run ----------------
int acc_run(const acc_prog_t *prog)
{
    uint32_t t0 = cycles();
    barrier();
    ACC_INST_ADDR = addr(prog->blocks[0]);
    ACC_INST_LEN  = prog->first_len;
    ACC_CTRL      = 1;
    uint32_t status;
    acc_n_polls = 0;
    do {
        status = ACC_STATUS;
        acc_n_polls++;
    } while (!(status & 2) && acc_n_polls < 50000000);
    barrier();
    acc_cyc_run  = cycles() - t0;
    acc_n_insts  = prog->n_insts;
    acc_n_blocks = prog->n_blocks;
    return (status & 2) && !(status & 4) ? 0 : -1;
}

// ---------------- all in one ----------------
static uint32_t gemm_blocks[ACC_GEMM_BLOCKS(ACC_MAX_M / T, ACC_MAX_K / T, ACC_MAX_N / T)][ACC_BLOCK_WORDS];
static uint32_t a_tiles[(ACC_MAX_M / T) * (ACC_MAX_K / T)][T];
static uint32_t b_tiles[(ACC_MAX_N / T) * (ACC_MAX_K / T)][T];
static uint32_t out_tiles[(ACC_MAX_M / T) * (ACC_MAX_N / T)][T * T];  // STORE_Q uses 4 words

int acc_gemm(const int8_t *a, const int8_t *b, int m, int k, int n,
             uint32_t mult, int shift, int8_t *out_i8, int32_t *out_i32)
{
    if (m <= 0 || k <= 0 || n <= 0 || m % T || k % T || n % T ||
        m > ACC_MAX_M || k > ACC_MAX_K || n > ACC_MAX_N)
        return -1;

    // tiles one after another: A and B along k, the output tiles along n
    acc_tiles_t at = { a_tiles[0], (k / T) * T, T };
    acc_tiles_t bt = { b_tiles[0], (k / T) * T, T };
    acc_tiles_t ot = { out_tiles[0], (n / T) * T * T, T * T };
    acc_prog_t prog = { gemm_blocks, ACC_GEMM_BLOCKS(ACC_MAX_M / T, ACC_MAX_K / T, ACC_MAX_N / T),
                        0, 0, 0 };

    uint32_t t0 = cycles();
    acc_pack_a(a, m, k, at);
    acc_pack_b(b, n, k, bt);
    uint32_t t1 = cycles();
    if (acc_build_gemm(&prog, at, bt, ot, m / T, k / T, n / T, out_i8 != 0, mult, shift))
        return -1;
    uint32_t t2 = cycles();
    if (acc_run(&prog))
        return -1;
    uint32_t t3 = cycles();
    if (out_i8) acc_unpack_i8(ot, m, n, out_i8);
    else        acc_unpack_i32(ot, m, n, out_i32);
    acc_cyc_pack   = t1 - t0;
    acc_cyc_build  = t2 - t1;
    acc_cyc_unpack = cycles() - t3;
    return 0;
}
