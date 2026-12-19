// The attention GEMMs in plain C, see baseline.h.
#include <stdint.h>

#include "baseline.h"

// REQUANT, the same arithmetic as quantizer.sv and requant() in attn_int8.py:
// round half up, arithmetic shift, clamp to int8 (zero point 0, no ReLU)
static int8_t requant(int32_t acc, uint32_t mult, int shift)
{
    int64_t prod = (int64_t)acc * (int64_t)mult;                 // mult < 2^31
    int64_t r = shift ? (prod + ((int64_t)1 << (shift - 1))) >> shift : prod;
    return (int8_t)(r < -128 ? -128 : r > 127 ? 127 : r);
}

void sw_gemm(const int8_t *a, const int8_t *b, int m, int k, int n,
             uint32_t mult, int shift, int8_t *out_i8, int32_t *out_i32)
{
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            const int8_t *ra = &a[i * k], *rb = &b[j * k];      // row i of A, row j of B
            int32_t sum = 0;
            for (int kk = 0; kk < k; kk++)
                sum += ra[kk] * rb[kk];
            if (out_i8) out_i8[i * n + j]  = requant(sum, mult, shift);
            else        out_i32[i * n + j] = sum;
        }
}
