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

#include "attn.h"
#include "attn_data.h"
#include "baseline.h"
#include "laps.h"
#include "softmax.h"

// softmax.c hard-codes these; they must match the Python definition
_Static_assert(SOFTMAX_EXP_FRAC == SM_EXP_FRAC && SOFTMAX_RECIP_SHIFT == SM_RECIP_SHIFT &&
               SOFTMAX_P_LEVELS == SM_P_LEVELS, "softmax.h does not match attn_data.h");

#define N   ATTN_N                    // 16 tokens
#define D   ATTN_D                    // 64 features
_Static_assert(N == ATTN_TOKENS && D == ATTN_FEATURES, "attn.c is built for 16 x 64");

static int cs;                        // current test case (index into attn_data.h)

// Results, row-major (both runs write them, then they are checked)
static int8_t  q[N][D], k[N][D], v[N][D];
static int32_t s[N][N];
static int8_t  p[N][N];
static int8_t  vt[D][N];              // V transposed (software run only)
static int8_t  o[N][D];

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

// ---------------- accelerator run (attn.c) ----------------
static laps_t acc_laps;

static int attention_acc(void)
{
    int err = attn_run(&attn_x[cs][0][0], &o[0][0], &acc_laps);
    attn_unpack(&q[0][0], &k[0][0], &v[0][0], &s[0][0], &p[0][0]);   // for checking
    return err;
}

static int setup(void)
{
    attn_params_t prm = {
        &attn_wq[0][0], &attn_wk[0][0], &attn_wv[0][0],
        ATTN_Q_MULT, ATTN_K_MULT, ATTN_V_MULT, ATTN_O_MULT, SM_MULT,
        ATTN_Q_SHIFT, ATTN_K_SHIFT, ATTN_V_SHIFT, ATTN_O_SHIFT, SM_SHIFT,
    };
    return attn_setup(&prm, 1);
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
