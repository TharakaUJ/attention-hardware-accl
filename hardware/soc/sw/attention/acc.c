// Driver for the GEMM accelerator, see acc.h.
#include <stdint.h>
#include <string.h>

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
enum { OP_HALT, OP_LOAD_ACT, OP_LOAD_WGT, OP_GEMM, OP_STORE, OP_FETCH, OP_REQUANT, OP_STORE_Q,
       OP_LOAD_SM, OP_SOFTMAX, OP_STORE_P };

#define T ACC_T

uint32_t acc_n_polls, acc_cyc_run;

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
// An int8 tile is T*T bytes, element (r, c) at byte r*T + c, so a tile row is T bytes.
// For out = A . B^T the GEMM computes C[r][c] = sum_k At[r][k] * Bt[k][c]:
//   A tile (i, kb):  At[r][k] = a[T i + r][T kb + k]        (a block of A as it is)
//   B tile (j, kb):  Bt[k][c] = b[T j + c][T kb + k]        (a block of B, transposed)
void acc_pack_a(const int8_t *a, int m, int k, acc_tiles_t t)
{
    for (int i = 0; i < m / T; i++)
        for (int kb = 0; kb < k / T; kb++) {
            int8_t *w = (int8_t *)tile(t, i, kb);
            for (int r = 0; r < T; r++)
                memcpy(&w[r * T], &a[(T * i + r) * k + T * kb], T);
        }
}

void acc_pack_b(const int8_t *b, int n, int k, acc_tiles_t t)
{
    for (int j = 0; j < n / T; j++)
        for (int kb = 0; kb < k / T; kb++) {
            int8_t *w = (int8_t *)tile(t, j, kb);
            for (int c = 0; c < T; c++) {
                const int8_t *row = &b[(T * j + c) * k + T * kb];   // b[T j + c][T kb + kk]
                for (int kk = 0; kk < T; kk++)
                    w[kk * T + c] = row[kk];
            }
        }
}

void acc_unpack_i8(acc_tiles_t t, int m, int n, int8_t *out)
{
    for (int i = 0; i < m / T; i++)
        for (int j = 0; j < n / T; j++) {
            const int8_t *w = (const int8_t *)tile(t, i, j);
            for (int r = 0; r < T; r++)
                memcpy(&out[(T * i + r) * n + T * j], &w[r * T], T);
        }
}

void acc_unpack_i32(acc_tiles_t t, int m, int n, int32_t *out)
{
    for (int i = 0; i < m / T; i++)
        for (int j = 0; j < n / T; j++) {
            const int32_t *w = (const int32_t *)tile(t, i, j);
            for (int r = 0; r < T; r++)
                memcpy(&out[(T * i + r) * n + T * j], &w[r * T], T * sizeof(int32_t));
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

static void begin_program(acc_prog_t *prog)
{
    cur = prog;
    cur_block = cur_slot = 0;
    overflow = 0;
    prog->n_insts = 0;
}

// HALT, then fill in the FETCH lengths. Every block but the last is full: 15 instructions
// + FETCH = 32 words. The last has cur_slot instructions and no FETCH.
static int end_program(void)
{
    emit(OP_HALT, 0, 0, 0);
    if (overflow) return -1;
    uint32_t last_len = 2 * cur_slot;
    for (uint32_t b = 0; b < cur_block; b++)
        cur->blocks[b][2 * ACC_BLOCK_INSTS] |= (b + 1 == cur_block) ? last_len : ACC_BLOCK_WORDS;
    cur->n_blocks  = cur_block + 1;
    cur->first_len = cur_block == 0 ? last_len : ACC_BLOCK_WORDS;
    return 0;
}

int acc_build_gemm(acc_prog_t *prog, acc_tiles_t a, acc_tiles_t b, acc_tiles_t out,
                   int mt, int kt, int nt, int requant, uint32_t mult, int shift)
{
    if (shift < 0 || shift > 62 || prog->max_blocks == 0) return -1;
    begin_program(prog);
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
    return end_program();
}

int acc_build_softmax(acc_prog_t *prog, acc_tiles_t s, acc_tiles_t p, int rows,
                      uint32_t mult, int shift)
{
    // a row spanning several tiles is read / written in one piece: those tiles must follow
    int several = ACC_SM_COLS > T;
    if ((several && (s.col_step != ACC_TW32 || p.col_step != ACC_TW)) ||
        rows % ACC_SM_ROWS || shift < 0 || shift > 62 || prog->max_blocks == 0)
        return -1;
    begin_program(prog);
    for (int r = 0; r < rows; r += ACC_SM_ROWS) {
        // first row r: tile row r / T, row r % T inside it (0 when ACC_SM_ROWS == T)
        uint32_t *in  = tile(s, r / T, 0) + (r % T) * T;        // T int32 words per row
        uint32_t *out = tile(p, r / T, 0) + (r % T) * T / 4;    // T bytes per row
        emit(OP_LOAD_SM, 0, 0, addr(in));
        emit(OP_SOFTMAX, 0, (uint32_t)shift, mult);
        emit(OP_STORE_P, 0, 0, addr(out));
    }
    return end_program();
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
    acc_cyc_run = cycles() - t0;
    return (status & 2) && !(status & 4) ? 0 : -1;
}
