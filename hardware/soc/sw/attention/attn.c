// The attention on the accelerator, see attn.h.
//
// Every matrix stays in tile form between stages (grids of ACC_T x ACC_T tiles):
//   Q   = X Wq^T    A = X,       B = Wq (packed once)
//   K^T = Wk X^T    A = Wk,      B = X
//   V   = X Wv^T    A = X,       B = Wv
//   S   = Q K^T     A = Q tiles, B = K^T tiles read as the transposed grid
//   P   = softmax(S), row by row on the softmax unit
//   O   = P V       A = P tiles, B = V tiles read as the transposed grid
#include <stdint.h>
#include <stdio.h>

#include "acc.h"
#include "attn.h"

#define N   ATTN_TOKENS
#define D   ATTN_FEATURES
_Static_assert(N == ACC_SM_COLS, "the softmax unit is built for rows of ACC_SM_COLS");
#define NT  (N / ACC_T)               // tiles along N
#define DT  (D / ACC_T)               // tiles along D
#define TW    ACC_TW                  // words per int8 tile
#define TW32  ACC_TW32                // words per int32 tile

static uint32_t wq_b[DT * DT][TW], wk_a[DT * DT][TW], wv_b[DT * DT][TW];   // packed once
static uint32_t x_a[NT * DT][TW], x_b[NT * DT][TW];                        // X as A and as B
static uint32_t q_t[NT * DT][TW];     // Q   NT x DT tiles
static uint32_t kt_t[DT * NT][TW];    // K^T DT x NT tiles
static uint32_t v_t[NT * DT][TW];     // V   NT x DT tiles
static uint32_t s_t[NT * NT][TW32];   // S   NT x NT int32 tiles
static uint32_t p_a[NT * NT][TW];     // P   NT x NT tiles
static uint32_t o_t[NT * DT][TW];     // O   NT x DT tiles

// tile (r, c) at base + r * row_step + c * col_step words
#define VIEW(buf, row_step, col_step)  ((acc_tiles_t){ &(buf)[0][0], (row_step), (col_step) })
#define X_A   VIEW(x_a,  DT * TW, TW)
#define X_B   VIEW(x_b,  DT * TW, TW)
#define WQ_B  VIEW(wq_b, DT * TW, TW)
#define WK_A  VIEW(wk_a, DT * TW, TW)
#define WV_B  VIEW(wv_b, DT * TW, TW)
#define Q_T   VIEW(q_t,  DT * TW, TW)
#define KT_T  VIEW(kt_t, NT * TW, TW)
#define V_T   VIEW(v_t,  DT * TW, TW)
#define S_T   VIEW(s_t,  NT * TW32, TW32)
#define P_A   VIEW(p_a,  NT * TW, TW)
#define O_T   VIEW(o_t,  DT * TW, TW)
// The same tiles read as the transposed grid (steps swapped):
//   B of S = Q K^T is K:   B tile (j, kb) = K^T tile (kb, j)
//   B of O = P V   is V^T: B tile (j, kb) = V tile (kb, j)
#define K_AS_B  VIEW(kt_t, TW, NT * TW)
#define V_AS_B  VIEW(v_t,  TW, DT * TW)

#define PROG(name, mt, kt, nt) \
    static uint32_t name##_blocks[ACC_GEMM_BLOCKS(mt, kt, nt)][ACC_BLOCK_WORDS]; \
    static acc_prog_t name = { name##_blocks, ACC_GEMM_BLOCKS(mt, kt, nt), 0, 0, 0 }
PROG(prog_q,  NT, DT, DT);            // Q   = X Wq^T
PROG(prog_kt, DT, DT, NT);            // K^T = Wk X^T
PROG(prog_v,  NT, DT, DT);            // V   = X Wv^T
PROG(prog_s,  NT, DT, NT);            // S   = Q K^T
PROG(prog_o,  NT, NT, DT);            // O   = P V
static uint32_t prog_p_blocks[ACC_SM_BLOCKS(N)][ACC_BLOCK_WORDS];
static acc_prog_t prog_p = { prog_p_blocks, ACC_SM_BLOCKS(N), 0, 0, 0 };    // P = softmax(S)

int attn_setup(const attn_params_t *p, int verbose)
{
    uint32_t t0 = cycles();
    acc_pack_b(p->wq, D, D, WQ_B);
    acc_pack_a(p->wk, D, D, WK_A);
    acc_pack_b(p->wv, D, D, WV_B);
    uint32_t t1 = cycles();
    int err = 0;
    err |= acc_build_gemm(&prog_q,  X_A,  WQ_B,   Q_T,  NT, DT, DT, 1, p->q_mult, p->q_shift);
    err |= acc_build_gemm(&prog_kt, WK_A, X_B,    KT_T, DT, DT, NT, 1, p->k_mult, p->k_shift);
    err |= acc_build_gemm(&prog_v,  X_A,  WV_B,   V_T,  NT, DT, DT, 1, p->v_mult, p->v_shift);
    err |= acc_build_gemm(&prog_s,  Q_T,  K_AS_B, S_T,  NT, DT, NT, 0, 0, 0);
    err |= acc_build_softmax(&prog_p, S_T, P_A, N, p->sm_mult, p->sm_shift);
    err |= acc_build_gemm(&prog_o,  P_A,  V_AS_B, O_T,  NT, NT, DT, 1, p->o_mult, p->o_shift);
    uint32_t t2 = cycles();

    if (verbose) {
        const acc_prog_t *progs[] = { &prog_q, &prog_kt, &prog_v, &prog_s, &prog_p, &prog_o };
        const char *names[] = { "Q", "K^T", "V", "S", "P", "O" };
        uint32_t bytes = 0;
        printf("\nsetup (once): pack weights %lu cycles, build programs %lu cycles\n",
               (unsigned long)(t1 - t0), (unsigned long)(t2 - t1));
        for (int i = 0; i < 6; i++) {
            printf("  program %-4s %5lu instructions, %3lu blocks\n", names[i],
                   (unsigned long)progs[i]->n_insts, (unsigned long)progs[i]->n_blocks);
            bytes += progs[i]->max_blocks * ACC_BLOCK_WORDS * 4;
        }
        printf("  program memory %lu bytes\n", (unsigned long)bytes);
    }
    return err;
}

int attn_run(const int8_t *x, int8_t *o, laps_t *l)
{
    static laps_t dummy;
    if (!l) l = &dummy;
    int err = 0;
    lap_start(l);
    acc_pack_a(x, N, D, X_A);
    acc_pack_b(x, N, D, X_B);
    lap(l, "pack X", 0);
    err |= acc_run(&prog_q);   lap(l, "Q", acc_cyc_run);
    err |= acc_run(&prog_kt);  lap(l, "K^T", acc_cyc_run);
    err |= acc_run(&prog_v);   lap(l, "V", acc_cyc_run);
    err |= acc_run(&prog_s);   lap(l, "S", acc_cyc_run);
    err |= acc_run(&prog_p);   lap(l, "softmax", acc_cyc_run);
    err |= acc_run(&prog_o);   lap(l, "O", acc_cyc_run);
    acc_unpack_i8(O_T, N, D, o);
    lap(l, "unpack O", 0);
    return err;
}

void attn_unpack(int8_t *q, int8_t *k, int8_t *v, int32_t *s, int8_t *p)
{
    static int8_t kt[D][N];
    acc_unpack_i8(Q_T, N, D, q);
    acc_unpack_i8(KT_T, D, N, &kt[0][0]);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < D; j++) k[i * D + j] = kt[j][i];
    acc_unpack_i8(V_T, N, D, v);
    acc_unpack_i32(S_T, N, N, s);
    acc_unpack_i8(P_A, N, N, p);
}
