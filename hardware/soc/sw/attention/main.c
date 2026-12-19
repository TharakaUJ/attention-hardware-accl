// Full attention on the accelerator, built up step by step (see model/attn_int8.py).
//   Q, K, V = REQUANT(X W^T)   accelerator   int8, 16 x 64
//   S       = Q K^T            accelerator   int32, 16 x 16
//   P       = softmax(S)       Nios V        int8 0..127, 16 x 16 (softmax.c)
//   O       = REQUANT(P V)     accelerator   int8, 16 x 64
// each compared with the Python model.
#include <stdint.h>
#include <stdio.h>

#include "acc.h"
#include "attn_data.h"
#include "cycles.h"
#include "softmax.h"

// softmax.c hard-codes these; they must match the Python definition
_Static_assert(SOFTMAX_EXP_FRAC == SM_EXP_FRAC && SOFTMAX_RECIP_SHIFT == SM_RECIP_SHIFT &&
               SOFTMAX_P_LEVELS == SM_P_LEVELS, "softmax.h does not match attn_data.h");

static int8_t  q[ATTN_N][ATTN_D], k[ATTN_N][ATTN_D], v[ATTN_N][ATTN_D];
static int32_t s[ATTN_N][ATTN_N];
static int8_t  p[ATTN_N][ATTN_N];
static int8_t  vt[ATTN_D][ATTN_N];          // V transposed, for O = P V
static int8_t  o[ATTN_N][ATTN_D];

// Compare a matrix with the expected one; print the first few differences
static int check_i8(const char *name, const int8_t *got, const int8_t *exp, int rows, int cols)
{
    int errors = 0;
    for (int i = 0; i < rows * cols; i++)
        if (got[i] != exp[i]) {
            if (errors < 8)
                printf("  %s[%d][%d] = %d, expected %d\n", name, i / cols, i % cols, got[i], exp[i]);
            errors++;
        }
    printf("%s: %d x %d, %d mismatches\n", name, rows, cols, errors);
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
    printf("%s: %d x %d, %d mismatches\n", name, rows, cols, errors);
    return errors;
}

// One line of the timing table for the acc_gemm call that just finished
static uint32_t total_cpu, total_acc;

static void stats(const char *name)
{
    uint32_t cpu = acc_cyc_pack + acc_cyc_build + acc_cyc_unpack;
    printf("%-8s %5lu insts %8lu %8lu %8lu %8lu   %8lu\n", name, (unsigned long)acc_n_insts,
           (unsigned long)acc_cyc_pack, (unsigned long)acc_cyc_build, (unsigned long)acc_cyc_unpack,
           (unsigned long)acc_cyc_run, (unsigned long)(cpu + acc_cyc_run));
    total_cpu += cpu;
    total_acc += acc_cyc_run;
}

// A step done only on the Nios
static void cpu_stats(const char *name, uint32_t cyc)
{
    printf("%-8s %35s %8s   %8lu\n", name, "on the Nios", "", (unsigned long)cyc);
    total_cpu += cyc;
}

int main(void)
{
    printf("\nattention accelerator: full attention\n");

    // not plausible results, so a missing write shows up as a mismatch
    for (int i = 0; i < ATTN_N; i++) {
        for (int j = 0; j < ATTN_D; j++) q[i][j] = k[i][j] = v[i][j] = o[i][j] = 0x55;
        for (int j = 0; j < ATTN_N; j++) { s[i][j] = 0x55555555; p[i][j] = 0x55; }
    }

    printf("clock cycles (50 MHz)        pack    build   unpack accelerator   total\n");
    uint32_t t_start = cycles(), t0;

    // Q, K, V = REQUANT(X W^T): A = X, B = W[out][in]
    if (acc_gemm(&attn_x[0][0], &attn_wq[0][0], ATTN_N, ATTN_D, ATTN_D,
                 ATTN_Q_MULT, ATTN_Q_SHIFT, &q[0][0], 0)) goto acc_fail;
    stats("Q");
    if (acc_gemm(&attn_x[0][0], &attn_wk[0][0], ATTN_N, ATTN_D, ATTN_D,
                 ATTN_K_MULT, ATTN_K_SHIFT, &k[0][0], 0)) goto acc_fail;
    stats("K");
    if (acc_gemm(&attn_x[0][0], &attn_wv[0][0], ATTN_N, ATTN_D, ATTN_D,
                 ATTN_V_MULT, ATTN_V_SHIFT, &v[0][0], 0)) goto acc_fail;
    stats("V");

    // S = Q K^T: A = Q, B = K as it is (acc_gemm computes A . B^T), int32 out
    if (acc_gemm(&q[0][0], &k[0][0], ATTN_N, ATTN_D, ATTN_N, 0, 0, 0, &s[0][0])) goto acc_fail;
    stats("S");

    // P = softmax(S) on the Nios
    t0 = cycles();
    softmax_rows(&s[0][0], ATTN_N, ATTN_N, SM_MULT, SM_SHIFT, sm_exp_table, &p[0][0]);
    cpu_stats("softmax", cycles() - t0);

    // O = REQUANT(P V): acc_gemm computes A . B^T, so B = V^T
    t0 = cycles();
    for (int i = 0; i < ATTN_N; i++)
        for (int j = 0; j < ATTN_D; j++) vt[j][i] = v[i][j];
    cpu_stats("V^T", cycles() - t0);
    if (acc_gemm(&p[0][0], &vt[0][0], ATTN_N, ATTN_N, ATTN_D,
                 ATTN_O_MULT, ATTN_O_SHIFT, &o[0][0], 0)) goto acc_fail;
    stats("O");
    uint32_t t_total = cycles() - t_start;     // includes the printfs above

    printf("sum: Nios %lu, accelerator %lu cycles = %lu us at 50 MHz "
           "(wall clock with printf %lu us)\n",
           (unsigned long)total_cpu, (unsigned long)total_acc,
           (unsigned long)((total_cpu + total_acc) / 50), (unsigned long)(t_total / 50));

    int errors = 0;
    errors += check_i8("Q", &q[0][0], &attn_expected_q[0][0], ATTN_N, ATTN_D);
    errors += check_i8("K", &k[0][0], &attn_expected_k[0][0], ATTN_N, ATTN_D);
    errors += check_i8("V", &v[0][0], &attn_expected_v[0][0], ATTN_N, ATTN_D);
    errors += check_i32("S", &s[0][0], &attn_expected_s[0][0], ATTN_N, ATTN_N);
    errors += check_i8("P", &p[0][0], &attn_expected_p[0][0], ATTN_N, ATTN_N);
    errors += check_i8("O", &o[0][0], &attn_expected_o[0][0], ATTN_N, ATTN_D);
    printf("P row 0: %d %d %d %d ...\n", p[0][0], p[0][1], p[0][2], p[0][3]);
    printf("O row 0: %d %d %d %d ...\n", o[0][0], o[0][1], o[0][2], o[0][3]);
    printf(errors ? "FAIL\n" : "PASS\n");
    return 0;

acc_fail:
    printf("FAIL: accelerator error or timeout\n");
    return 1;
}
