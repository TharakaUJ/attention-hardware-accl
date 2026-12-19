// Integer softmax, see softmax.h and softmax_fixed() in model/attn_int8.py.
#include <stdint.h>

#include "softmax.h"

void softmax_rows(const int32_t *s, int rows, int cols, uint32_t mult, int shift,
                  const uint16_t *exp_table, int8_t *p)
{
    uint32_t e[SOFTMAX_MAX_COLS];

    for (int i = 0; i < rows; i++) {
        const int32_t *row = &s[i * cols];

        // 1. row maximum
        int32_t max = row[0];
        for (int j = 1; j < cols; j++)
            if (row[j] > max) max = row[j];

        // 2. + 3. e = 2^-t with t = (max - s) * c * log2(e) in Q8
        uint32_t sum = 0;
        for (int j = 0; j < cols; j++) {
            uint64_t y = (uint64_t)((int64_t)max - row[j]);                 // >= 0
            uint64_t t = (y * mult + (1ull << (shift - 1))) >> shift;
            uint64_t n = t >> SOFTMAX_EXP_FRAC;                              // integer part
            uint32_t f = (uint32_t)(t & ((1u << SOFTMAX_EXP_FRAC) - 1));     // fraction
            e[j] = n < 16 ? (uint32_t)exp_table[f] >> n : 0;
            sum += e[j];
        }

        // 4. one reciprocal per row, 5. P = e * r, rounded
        uint32_t r = ((uint32_t)SOFTMAX_P_LEVELS << SOFTMAX_RECIP_SHIFT) / sum;
        for (int j = 0; j < cols; j++)
            p[i * cols + j] = (int8_t)((e[j] * r + (1u << (SOFTMAX_RECIP_SHIFT - 1)))
                                       >> SOFTMAX_RECIP_SHIFT);
    }
}
