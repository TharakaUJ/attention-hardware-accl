// Integer softmax, bit-exact copy of softmax_fixed() in model/attn_int8.py.
#pragma once
#include <stdint.h>

// Fixed parts of the definition (must match attn_int8.py; main.c checks them)
#define SOFTMAX_EXP_FRAC     8      // fraction bits of t, table has 2^8 entries
#define SOFTMAX_RECIP_SHIFT  24
#define SOFTMAX_P_LEVELS     127
#define SOFTMAX_MAX_COLS     64

// p[i][j] = softmax of row i of s, as int8 0..127.
//   s          [rows][cols] int32 scores (S = Q K^T)
//   mult/shift t = (y * mult + half) >> shift turns y = max - s into y * c * log2(e) in Q8
//   exp_table  2^SOFTMAX_EXP_FRAC entries of 2^-(f / 2^SOFTMAX_EXP_FRAC) in Q15
void softmax_rows(const int32_t *s, int rows, int cols, uint32_t mult, int shift,
                  const uint16_t *exp_table, int8_t *p);
