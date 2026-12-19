// Full attention on the accelerator, built up step by step (see model/attn_int8.py).
// Now:  Q, K, V = REQUANT(X W^T)   (int8, 16 x 64)
//       S       = Q K^T            (int32, 16 x 16)
// each compared with the Python model.
#include <stdint.h>
#include <stdio.h>

#include "acc.h"
#include "attn_data.h"

static int8_t  q[ATTN_N][ATTN_D], k[ATTN_N][ATTN_D], v[ATTN_N][ATTN_D];
static int32_t s[ATTN_N][ATTN_N];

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

static void stats(const char *name)
{
    printf("%s: %lu instructions in %lu blocks, done after %lu polls\n", name,
           (unsigned long)acc_n_insts, (unsigned long)acc_n_blocks, (unsigned long)acc_n_polls);
}

int main(void)
{
    printf("\nattention accelerator: Q, K, V, S\n");

    // not plausible results, so a missing write shows up as a mismatch
    for (int i = 0; i < ATTN_N; i++) {
        for (int j = 0; j < ATTN_D; j++) q[i][j] = k[i][j] = v[i][j] = 0x55;
        for (int j = 0; j < ATTN_N; j++) s[i][j] = 0x55555555;
    }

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

    int errors = 0;
    errors += check_i8("Q", &q[0][0], &attn_expected_q[0][0], ATTN_N, ATTN_D);
    errors += check_i8("K", &k[0][0], &attn_expected_k[0][0], ATTN_N, ATTN_D);
    errors += check_i8("V", &v[0][0], &attn_expected_v[0][0], ATTN_N, ATTN_D);
    errors += check_i32("S", &s[0][0], &attn_expected_s[0][0], ATTN_N, ATTN_N);
    printf("S row 0: %ld %ld %ld %ld ...\n", (long)s[0][0], (long)s[0][1], (long)s[0][2], (long)s[0][3]);
    printf(errors ? "FAIL\n" : "PASS\n");
    return 0;

acc_fail:
    printf("FAIL: accelerator error or timeout\n");
    return 1;
}
