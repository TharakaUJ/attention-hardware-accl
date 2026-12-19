// Driver for the GEMM accelerator.
//
// The accelerator computes on 4x4 tiles. A matrix in memory is a grid of tiles:
//   int8 tile  = 4 words, word r = row r, element c in bits [8c +: 8]  (LOAD_*, STORE_Q)
//   int32 tile = 16 words, row by row                                  (STORE)
// An acc_tiles_t says where tile (r, c) is:  base + r * row_step + c * col_step  (in words).
// Swapping row_step and col_step gives the tiles of the transposed grid.
//
// Two ways to use it:
//   acc_gemm()        one call does everything (pack, build, run, unpack); simple, slow
//   building blocks   pack/build once, then only acc_run() per input (main.c)
#pragma once
#include <stdint.h>

#define ACC_T            4                          // tile size (systolic array 4 x 4)
#define ACC_BLOCK_WORDS  32                         // instruction buffer: 16 instructions
#define ACC_BLOCK_INSTS  (ACC_BLOCK_WORDS / 2 - 1)  // + 1 FETCH of the next block

typedef struct {
    uint32_t *base;
    int row_step, col_step;                         // in 32-bit words
} acc_tiles_t;

// A program: 32-word blocks chained with FETCH
typedef struct {
    uint32_t (*blocks)[ACC_BLOCK_WORDS];
    uint32_t max_blocks;                            // size of blocks[]
    uint32_t n_blocks, n_insts, first_len;          // set by acc_build_gemm
} acc_prog_t;

// Blocks needed for a GEMM of mt x nt output tiles with kt tiles along k
#define ACC_GEMM_INSTS(mt, kt, nt)   ((mt) * (nt) * (3 * (kt) + 2) + 1)
#define ACC_GEMM_BLOCKS(mt, kt, nt)  ((ACC_GEMM_INSTS(mt, kt, nt) + ACC_BLOCK_INSTS - 1) / ACC_BLOCK_INSTS)

// ---------------- building blocks ----------------
// Row-major int8 matrix -> tiles. For out = A . B^T:
//   acc_pack_a:  tile (i, kb) = block of a as it is          (a is [m][k])
//   acc_pack_b:  tile (j, kb) = block of b, transposed       (b is [n][k])
void acc_pack_a(const int8_t *a, int m, int k, acc_tiles_t t);
void acc_pack_b(const int8_t *b, int n, int k, acc_tiles_t t);
// Tiles -> row-major matrix [m][n]
void acc_unpack_i8(acc_tiles_t t, int m, int n, int8_t *out);
void acc_unpack_i32(acc_tiles_t t, int m, int n, int32_t *out);

// Write the program for out = A . B^T (mt x nt output tiles, kt tiles along k):
// per output tile kt x (LOAD_ACT, LOAD_WGT, GEMM), then REQUANT + STORE_Q (requant != 0,
// int8 tiles) or STORE (int32 tiles); HALT at the end. Returns 0, or -1 if it does not fit.
int acc_build_gemm(acc_prog_t *prog, acc_tiles_t a, acc_tiles_t b, acc_tiles_t out,
                   int mt, int kt, int nt, int requant, uint32_t mult, int shift);

// Run a built program and wait. Returns 0, or -1 on accelerator error or timeout.
int acc_run(const acc_prog_t *prog);

// ---------------- all in one ----------------
#define ACC_MAX_M  16
#define ACC_MAX_N  64
#define ACC_MAX_K  64

// out = A . B^T, the same as gemm() in model/attn_int8.py.
//   a  [m][k] int8, row-major;  b  [n][k] int8, row-major (for example W[out][in])
//   m, n, k   multiples of 4, at most ACC_MAX_M / N / K
//   out_i8 != NULL:  out_i8[m][n]  = REQUANT(sum, mult, shift)   (zero point 0, no ReLU)
//   out_i8 == NULL:  out_i32[m][n] = sum                          (int32)
// Returns 0, or -1 if the sizes are wrong, the accelerator reports an error or times out.
int acc_gemm(const int8_t *a, const int8_t *b, int m, int k, int n,
             uint32_t mult, int shift, int8_t *out_i8, int32_t *out_i32);

// Statistics of the last acc_run / acc_gemm call
extern uint32_t acc_n_insts;   // instructions in the program (with HALT)
extern uint32_t acc_n_blocks;  // 32-word blocks, chained with FETCH
extern uint32_t acc_n_polls;   // STATUS reads until done
extern uint32_t acc_cyc_pack, acc_cyc_build, acc_cyc_run, acc_cyc_unpack;   // clock cycles
