// Driver for the GEMM accelerator.
//
// The accelerator computes on T x T tiles (T = ACC_T). A matrix in memory is a grid of
// tiles, each row-major:
//   int8 tile  = T*T bytes = ACC_TW words, element (r, c) at byte r*T + c  (LOAD_*, STORE_Q)
//                (byte b of a word is bits [8b +: 8]: little-endian, as on the Nios V)
//   int32 tile = T*T words, element (r, c) at word r*T + c                (STORE)
// An acc_tiles_t says where tile (r, c) is:  base + r * row_step + c * col_step  (in words).
// Swapping row_step and col_step gives the tiles of the transposed grid.
//
// Use: pack constant matrices and build the programs once, then per input only pack the
// input, acc_run() the programs and unpack what the CPU needs (see main.c).
#pragma once
#include <stdint.h>

#define ACC_T            16                         // tile size (systolic array 16 x 16)
#define ACC_TW           (ACC_T * ACC_T / 4)        // words per int8 tile
#define ACC_TW32         (ACC_T * ACC_T)            // words per int32 tile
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

// Softmax unit (LOAD_SM / SOFTMAX / STORE_P), rows of ACC_SM_COLS values (the hardware
// parameter SM_COLS). Rows per SOFTMAX, as in accelerator.sv: one when a row fits in one
// tile (its words are then contiguous), else a whole tile row.
#define ACC_SM_COLS  16
#define ACC_SM_ROWS  (ACC_SM_COLS == ACC_T ? 1 : ACC_T)
#define ACC_SM_BLOCKS(rows)  ((3 * (rows) / ACC_SM_ROWS + 1 + ACC_BLOCK_INSTS - 1) / ACC_BLOCK_INSTS)

// Write the program for P = softmax(S) (softmax_fixed in attn_int8.py):
//   s     rows x ACC_SM_COLS int32 values, as int32 tiles; if a row spans several tiles,
//         the tiles of a tile row must follow each other (col_step ACC_TW32)
//   p     the same grid of int8 tiles (col_step ACC_TW if several), written by STORE_P
//   rows  a multiple of ACC_SM_ROWS
// Returns 0, or -1 if the layout does not fit the unit or the program does not fit.
int acc_build_softmax(acc_prog_t *prog, acc_tiles_t s, acc_tiles_t p, int rows,
                      uint32_t mult, int shift);

// Run a built program and wait. Returns 0, or -1 on accelerator error or timeout.
int acc_run(const acc_prog_t *prog);

// Statistics of the last acc_run call
extern uint32_t acc_n_polls;   // STATUS reads until done
extern uint32_t acc_cyc_run;   // clock cycles from start to done
