// Full attention, built up step by step (see model/attn_int8.py):
//   Q, K, V = REQUANT(X W^T)   GEMM     int8, 16 x 64
//   S       = Q K^T            GEMM     int32, 16 x 16
//   P       = softmax(S)       Nios V   int8 0..127, 16 x 16 (softmax.c)
//   O       = REQUANT(P V)     GEMM     int8, 16 x 64
// The same pipeline runs twice: GEMMs in plain C (baseline.c), then on the accelerator
// (acc.c). Both are compared with the Python model and timed per stage.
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

typedef void gemm_fn(const int8_t *a, const int8_t *b, int m, int k, int n,
                     uint32_t mult, int shift, int8_t *out_i8, int32_t *out_i32);

static int8_t  q[ATTN_N][ATTN_D], k[ATTN_N][ATTN_D], v[ATTN_N][ATTN_D];
static int32_t s[ATTN_N][ATTN_N];
static int8_t  p[ATTN_N][ATTN_N];
static int8_t  vt[ATTN_D][ATTN_N];          // V transposed, for O = P V
static int8_t  o[ATTN_N][ATTN_D];

// Cycles per stage: [run][stage], run 0 = software, 1 = accelerator
enum { ST_Q, ST_K, ST_V, ST_S, ST_SOFTMAX, ST_VT, ST_O, N_STAGES };
static const char *stage_name[N_STAGES] = { "Q", "K", "V", "S", "softmax", "V^T", "O" };
static uint32_t cyc[2][N_STAGES];
static uint32_t acc_run_cyc[N_STAGES];      // of the accelerator run: cycles the accelerator works

// acc_gemm with the gemm_fn signature; an accelerator error is remembered and reported
static int acc_failed;
static void acc_gemm_fn(const int8_t *a, const int8_t *b, int m, int k, int n,
                        uint32_t mult, int shift, int8_t *out_i8, int32_t *out_i32)
{
    if (acc_gemm(a, b, m, k, n, mult, shift, out_i8, out_i32)) acc_failed = 1;
}

static void attention(gemm_fn *gemm, uint32_t *t, uint32_t *acc_t)
{
    uint32_t t0;
#define STAGE(st, call) do { t0 = cycles(); call; t[st] = cycles() - t0; \
                             if (acc_t) acc_t[st] = acc_cyc_run; } while (0)

    STAGE(ST_Q, gemm(&attn_x[0][0], &attn_wq[0][0], ATTN_N, ATTN_D, ATTN_D,
                     ATTN_Q_MULT, ATTN_Q_SHIFT, &q[0][0], 0));
    STAGE(ST_K, gemm(&attn_x[0][0], &attn_wk[0][0], ATTN_N, ATTN_D, ATTN_D,
                     ATTN_K_MULT, ATTN_K_SHIFT, &k[0][0], 0));
    STAGE(ST_V, gemm(&attn_x[0][0], &attn_wv[0][0], ATTN_N, ATTN_D, ATTN_D,
                     ATTN_V_MULT, ATTN_V_SHIFT, &v[0][0], 0));
    // S = Q K^T: A = Q, B = K as it is (the GEMM computes A . B^T), int32 out
    STAGE(ST_S, gemm(&q[0][0], &k[0][0], ATTN_N, ATTN_D, ATTN_N, 0, 0, 0, &s[0][0]));
    if (acc_t) acc_t[ST_SOFTMAX] = acc_t[ST_VT] = 0;
    t0 = cycles();
    softmax_rows(&s[0][0], ATTN_N, ATTN_N, SM_MULT, SM_SHIFT, sm_exp_table, &p[0][0]);
    t[ST_SOFTMAX] = cycles() - t0;
    // O = REQUANT(P V), B = V^T
    t0 = cycles();
    for (int i = 0; i < ATTN_N; i++)
        for (int j = 0; j < ATTN_D; j++) vt[j][i] = v[i][j];
    t[ST_VT] = cycles() - t0;
    STAGE(ST_O, gemm(&p[0][0], &vt[0][0], ATTN_N, ATTN_N, ATTN_D,
                     ATTN_O_MULT, ATTN_O_SHIFT, &o[0][0], 0));
#undef STAGE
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
    for (int i = 0; i < ATTN_N; i++) {
        for (int j = 0; j < ATTN_D; j++) q[i][j] = k[i][j] = v[i][j] = o[i][j] = 0x55;
        for (int j = 0; j < ATTN_N; j++) { s[i][j] = 0x55555555; p[i][j] = 0x55; }
    }
}

static int check_outputs(const char *run)
{
    int e = 0;
    e += check_i8("Q", &q[0][0], &attn_expected_q[0][0], ATTN_N, ATTN_D);
    e += check_i8("K", &k[0][0], &attn_expected_k[0][0], ATTN_N, ATTN_D);
    e += check_i8("V", &v[0][0], &attn_expected_v[0][0], ATTN_N, ATTN_D);
    e += check_i32("S", &s[0][0], &attn_expected_s[0][0], ATTN_N, ATTN_N);
    e += check_i8("P", &p[0][0], &attn_expected_p[0][0], ATTN_N, ATTN_N);
    e += check_i8("O", &o[0][0], &attn_expected_o[0][0], ATTN_N, ATTN_D);
    printf("%s: Q K V S P O vs Python, %d mismatches\n", run, e);
    return e;
}

int main(void)
{
    printf("\nattention: software vs accelerator\n");
    int errors = 0;

    clear_outputs();
    attention(sw_gemm, cyc[0], 0);
    errors += check_outputs("software   ");

    clear_outputs();
    attention(acc_gemm_fn, cyc[1], acc_run_cyc);
    if (acc_failed) { printf("FAIL: accelerator error or timeout\n"); return 1; }
    errors += check_outputs("accelerator");
    printf("O row 0: %d %d %d %d ...\n", o[0][0], o[0][1], o[0][2], o[0][3]);

    // timing table
    uint32_t sum[2] = { 0, 0 }, sum_run = 0;
    printf("\nclock cycles (50 MHz)  software  accelerator  (accelerator busy)  speedup\n");
    for (int st = 0; st < N_STAGES; st++) {
        printf("%-8s           %10lu   %10lu   %10lu          %5lu.%01lux\n", stage_name[st],
               (unsigned long)cyc[0][st], (unsigned long)cyc[1][st], (unsigned long)acc_run_cyc[st],
               (unsigned long)(cyc[0][st] / cyc[1][st]),
               (unsigned long)(cyc[0][st] * 10 / cyc[1][st] % 10));
        sum[0] += cyc[0][st];
        sum[1] += cyc[1][st];
        sum_run += acc_run_cyc[st];
    }
    printf("total              %10lu   %10lu   %10lu          %5lu.%01lux\n",
           (unsigned long)sum[0], (unsigned long)sum[1], (unsigned long)sum_run,
           (unsigned long)(sum[0] / sum[1]), (unsigned long)(sum[0] * 10 / sum[1] % 10));
    printf("time               %7lu us   %7lu us\n",
           (unsigned long)(sum[0] / 50), (unsigned long)(sum[1] / 50));

    printf(errors ? "FAIL\n" : "PASS\n");
    return 0;
}
