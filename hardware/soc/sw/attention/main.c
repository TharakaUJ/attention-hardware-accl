// Full attention (see model/attn_int8.py):
//   Q, K, V = REQUANT(X W^T)   GEMM     int8, 16 x 64
//   S       = Q K^T            GEMM     int32, 16 x 16
//   P       = softmax(S)       Nios V   int8 0..127, 16 x 16 (softmax.c)
//   O       = REQUANT(P V)     GEMM     int8, 16 x 64
// The baseline (all in plain C, baseline.c) runs on case 0 for the speed comparison;
// the accelerator runs every test case (attn_data.h: trained and random inputs). Every
// run is compared with the Python model bit for bit and timed per stage.
#include <stdint.h>
#include <stdio.h>

#include "acc.h"
#include "attn_data.h"
#include "baseline.h"
#include "cycles.h"
#include "softmax.h"

// softmax.c hard-codes these; they must match the Python definition
_Static_assert(SOFTMAX_EXP_FRAC == SM_EXP_FRAC && SOFTMAX_RECIP_SHIFT == SM_RECIP_SHIFT &&
               SOFTMAX_P_LEVELS == SM_P_LEVELS, "softmax.h does not match attn_data.h");

#define N   ATTN_N                    // 16 tokens
#define D   ATTN_D                    // 64 features
_Static_assert(N == ACC_SM_COLS, "the softmax unit is built for rows of ACC_SM_COLS");
#define NT  (N / ACC_T)               // tiles along N
#define DT  (D / ACC_T)               // tiles along D

static int cs;                        // current test case (index into attn_data.h)

// Results, row-major (both runs write them, then they are checked)
static int8_t  q[N][D], k[N][D], v[N][D];
static int32_t s[N][N];
static int8_t  p[N][N];
static int8_t  vt[D][N];              // V transposed (software run only)
static int8_t  o[N][D];

// ---------------- timing: one "lap" per stage ----------------
#define MAX_LAPS 12
typedef struct {
    const char *name[MAX_LAPS];
    uint32_t cyc[MAX_LAPS], busy[MAX_LAPS];   // busy: cycles the accelerator ran
    int n;
    uint32_t t;
} laps_t;

static void lap_start(laps_t *l) { l->n = 0; l->t = cycles(); }

static void lap(laps_t *l, const char *name, uint32_t busy)
{
    uint32_t now = cycles();
    l->name[l->n] = name;
    l->cyc[l->n]  = now - l->t;
    l->busy[l->n] = busy;
    l->n++;
    l->t = cycles();
}

static uint32_t lap_total(const laps_t *l)
{
    uint32_t sum = 0;
    for (int i = 0; i < l->n; i++) sum += l->cyc[i];
    return sum;
}

static void lap_print(const char *title, const laps_t *l)
{
    uint32_t busy = 0;
    printf("\n%s (clock cycles, 50 MHz)          accelerator busy\n", title);
    for (int i = 0; i < l->n; i++) {
        printf("  %-10s %10lu", l->name[i], (unsigned long)l->cyc[i]);
        if (l->busy[i]) printf("   %10lu", (unsigned long)l->busy[i]);
        printf("\n");
        busy += l->busy[i];
    }
    uint32_t total = lap_total(l);
    printf("  %-10s %10lu   %10lu   = %lu us\n", "total", (unsigned long)total,
           (unsigned long)busy, (unsigned long)(total / 50));
}

// ---------------- software run ----------------
static laps_t sw_laps;

static void attention_sw(void)
{
    laps_t *l = &sw_laps;
    lap_start(l);
    sw_gemm(&attn_x[cs][0][0], &attn_wq[0][0], N, D, D, ATTN_Q_MULT, ATTN_Q_SHIFT, &q[0][0], 0);
    lap(l, "Q", 0);
    sw_gemm(&attn_x[cs][0][0], &attn_wk[0][0], N, D, D, ATTN_K_MULT, ATTN_K_SHIFT, &k[0][0], 0);
    lap(l, "K", 0);
    sw_gemm(&attn_x[cs][0][0], &attn_wv[0][0], N, D, D, ATTN_V_MULT, ATTN_V_SHIFT, &v[0][0], 0);
    lap(l, "V", 0);
    sw_gemm(&q[0][0], &k[0][0], N, D, N, 0, 0, 0, &s[0][0]);
    lap(l, "S", 0);
    softmax_rows(&s[0][0], N, N, SM_MULT, SM_SHIFT, sm_exp_table, &p[0][0]);
    lap(l, "softmax", 0);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < D; j++) vt[j][i] = v[i][j];
    lap(l, "V^T", 0);
    sw_gemm(&p[0][0], &vt[0][0], N, N, D, ATTN_O_MULT, ATTN_O_SHIFT, &o[0][0], 0);
    lap(l, "O", 0);
}

// ---------------- accelerator run ----------------
// Every matrix stays in tile form between stages. Grids of int8 tiles (4 words each):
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

// Once: pack the weights, build the six programs
static int setup(void)
{
    uint32_t t0 = cycles();
    acc_pack_b(&attn_wq[0][0], D, D, WQ_B);
    acc_pack_a(&attn_wk[0][0], D, D, WK_A);
    acc_pack_b(&attn_wv[0][0], D, D, WV_B);
    uint32_t t1 = cycles();
    int err = 0;
    err |= acc_build_gemm(&prog_q,  X_A,  WQ_B,   Q_T,  NT, DT, DT, 1, ATTN_Q_MULT, ATTN_Q_SHIFT);
    err |= acc_build_gemm(&prog_kt, WK_A, X_B,    KT_T, DT, DT, NT, 1, ATTN_K_MULT, ATTN_K_SHIFT);
    err |= acc_build_gemm(&prog_v,  X_A,  WV_B,   V_T,  NT, DT, DT, 1, ATTN_V_MULT, ATTN_V_SHIFT);
    err |= acc_build_gemm(&prog_s,  Q_T,  K_AS_B, S_T,  NT, DT, NT, 0, 0, 0);
    err |= acc_build_softmax(&prog_p, S_T, P_A, N, SM_MULT, SM_SHIFT);
    err |= acc_build_gemm(&prog_o,  P_A,  V_AS_B, O_T,  NT, NT, DT, 1, ATTN_O_MULT, ATTN_O_SHIFT);
    uint32_t t2 = cycles();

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
    return err;
}

// Per input: pack X, run the programs, unpack O
static laps_t acc_laps;

static int attention_acc(void)
{
    laps_t *l = &acc_laps;
    int err = 0;
    lap_start(l);
    acc_pack_a(&attn_x[cs][0][0], N, D, X_A);
    acc_pack_b(&attn_x[cs][0][0], N, D, X_B);
    lap(l, "pack X", 0);
    err |= acc_run(&prog_q);   lap(l, "Q", acc_cyc_run);
    err |= acc_run(&prog_kt);  lap(l, "K^T", acc_cyc_run);
    err |= acc_run(&prog_v);   lap(l, "V", acc_cyc_run);
    err |= acc_run(&prog_s);   lap(l, "S", acc_cyc_run);
    err |= acc_run(&prog_p);   lap(l, "softmax", acc_cyc_run);
    err |= acc_run(&prog_o);   lap(l, "O", acc_cyc_run);
    acc_unpack_i8(O_T, N, D, &o[0][0]);
    lap(l, "unpack O", 0);

    // only for checking (not timed): Q, K, V, S, P back to row-major
    static int8_t kt[D][N];
    acc_unpack_i32(S_T, N, N, &s[0][0]);
    acc_unpack_i8(P_A, N, N, &p[0][0]);
    acc_unpack_i8(Q_T, N, D, &q[0][0]);
    acc_unpack_i8(KT_T, D, N, &kt[0][0]);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < D; j++) k[i][j] = kt[j][i];
    acc_unpack_i8(V_T, N, D, &v[0][0]);
    return err;
}

// ---------------- checking ----------------
static int check_i8(const char *name, const int8_t *got, const int8_t *exp, int rows, int cols)
{
    int errors = 0;
    for (int i = 0; i < rows * cols; i++)
        if (got[i] != exp[i]) {
            if (errors < 8)
                printf("  %s[%d][%d] = %d, expected %d\n", name, i / cols, i % cols, got[i], exp[i]);
            errors++;
        }
    return errors;
}

static int check_i32(const char *name, const int32_t *got, const int32_t *exp, int rows, int cols)
{
    int errors = 0;
    for (int i = 0; i < rows * cols; i++)
        if (got[i] != exp[i]) {
            if (errors < 8)
                printf("  %s[%d][%d] = %ld, expected %ld\n", name, i / cols, i % cols,
                       (long)got[i], (long)exp[i]);
            errors++;
        }
    return errors;
}

// not plausible results, so a missing write shows up as a mismatch
static void clear_outputs(void)
{
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < D; j++) q[i][j] = k[i][j] = v[i][j] = o[i][j] = 0x55;
        for (int j = 0; j < N; j++) { s[i][j] = 0x55555555; p[i][j] = 0x55; }
    }
}

static int check_outputs(const char *run)
{
    int e = 0;
    e += check_i8("Q", &q[0][0], &attn_expected_q[cs][0][0], N, D);
    e += check_i8("K", &k[0][0], &attn_expected_k[cs][0][0], N, D);
    e += check_i8("V", &v[0][0], &attn_expected_v[cs][0][0], N, D);
    e += check_i32("S", &s[0][0], &attn_expected_s[cs][0][0], N, N);
    e += check_i8("P", &p[0][0], &attn_expected_p[cs][0][0], N, N);
    e += check_i8("O", &o[0][0], &attn_expected_o[cs][0][0], N, D);
    printf("%-11s case %d (%-9s): Q K V S P O vs Python, %d mismatches", run, cs,
           attn_case_name[cs], e);
    return e;
}

int main(void)
{
    printf("\nattention accelerator demo: 16 x 16 tokens x 64 features, %d test cases\n",
           ATTN_CASES);
    int errors = 0;

    // software baseline, case 0
    cs = 0;
    clear_outputs();
    attention_sw();
    errors += check_outputs("software");
    printf("\n");

    // accelerator: every case
    if (setup()) { printf("FAIL: program does not fit\n"); return 1; }
    uint32_t acc_case0 = 0;
    for (cs = 0; cs < ATTN_CASES; cs++) {
        clear_outputs();
        if (attention_acc()) { printf("FAIL: accelerator error or timeout\n"); return 1; }
        errors += check_outputs("accelerator");
        printf(", %lu cycles\n", (unsigned long)lap_total(&acc_laps));
        if (cs == 0) acc_case0 = lap_total(&acc_laps);
    }

    // timing of case 0 (acc_laps holds the last case; all cases take the same time)
    lap_print("software, case 0", &sw_laps);
    lap_print("accelerator, last case", &acc_laps);
    uint32_t t_sw = lap_total(&sw_laps);
    printf("\nspeedup (case 0) %lu.%01lux\n", (unsigned long)(t_sw / acc_case0),
           (unsigned long)(t_sw * 10 / acc_case0 % 10));

    printf(errors ? "FAIL: %d mismatches\n" : "PASS: all %d cases match the Python model\n",
           errors ? errors : ATTN_CASES);
    return 0;
}
