// Driver for the GEMM accelerator: tiled matrix multiply out = A . B^T.
#pragma once
#include <stdint.h>

// Largest matrices acc_gemm accepts (sizes the static buffers in acc.c)
#define ACC_MAX_M  16
#define ACC_MAX_N  64
#define ACC_MAX_K  64

// out = A . B^T on the accelerator, the same as gemm() in model/attn_int8.py.
//   a  [m][k] int8, row-major
//   b  [n][k] int8, row-major (for example W[out][in])
//   m, n, k   multiples of 4, at most ACC_MAX_M / N / K
//   out_i8 != NULL:  out_i8[m][n]  = REQUANT(sum, mult, shift)   (zero point 0, no ReLU)
//   out_i8 == NULL:  out_i32[m][n] = sum                          (int32)
// Returns 0, or -1 if the sizes are wrong, the accelerator reports an error or times out.
int acc_gemm(const int8_t *a, const int8_t *b, int m, int k, int n,
             uint32_t mult, int shift, int8_t *out_i8, int32_t *out_i32);

// Statistics of the last acc_gemm call
extern uint32_t acc_n_insts;   // instructions in the program (with HALT)
extern uint32_t acc_n_blocks;  // 32-word blocks, chained with FETCH
extern uint32_t acc_n_polls;   // STATUS reads until done
extern uint32_t acc_cyc_pack, acc_cyc_build, acc_cyc_run, acc_cyc_unpack;   // clock cycles
