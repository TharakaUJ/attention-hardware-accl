// The attention on the accelerator: O = softmax(Q K^T / 8) V for 16 tokens x 64 features,
// int8 in and out (see model/attn_int8.py for the exact arithmetic).
#pragma once
#include <stdint.h>

#include "laps.h"

#define ATTN_TOKENS    16
#define ATTN_FEATURES  64

typedef struct {
    const int8_t *wq, *wk, *wv;          // [64][64] int8, W[out][in]
    uint32_t q_mult, k_mult, v_mult, o_mult, sm_mult;
    int      q_shift, k_shift, v_shift, o_shift, sm_shift;
} attn_params_t;

// Once: pack the weights and build the six accelerator programs. verbose: print their sizes.
int attn_setup(const attn_params_t *p, int verbose);

// Per input: x [16][64] int8 -> o [16][64] int8. laps (may be NULL) gets one entry per
// stage. Returns 0, or -1 on an accelerator error or timeout.
int attn_run(const int8_t *x, int8_t *o, laps_t *laps);

// The intermediates of the last run, row-major (for checking): q, k, v [16][64],
// s [16][16] int32, p [16][16]
void attn_unpack(int8_t *q, int8_t *k, int8_t *v, int32_t *s, int8_t *p);
