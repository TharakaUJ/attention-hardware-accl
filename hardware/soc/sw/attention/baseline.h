// The attention GEMMs in plain C on the Nios V, no accelerator: the speed baseline.
#pragma once
#include <stdint.h>

// Same arguments and results as acc_gemm (acc.h): out = A . B^T,
//   out_i8 != NULL:  out_i8[m][n]  = REQUANT(sum, mult, shift)
//   out_i8 == NULL:  out_i32[m][n] = sum
void sw_gemm(const int8_t *a, const int8_t *b, int m, int k, int n,
             uint32_t mult, int shift, int8_t *out_i8, int32_t *out_i32);
