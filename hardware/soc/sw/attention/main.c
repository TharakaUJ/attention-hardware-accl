// Full attention on the accelerator, built up step by step (see model/attn_int8.py).
// Now: Q = REQUANT(X Wq^T), all 16 x 64, compared with the Python model.
#include <stdint.h>
#include <stdio.h>

#include "acc.h"
#include "attn_data.h"

static int8_t q[ATTN_N][ATTN_D];

// Compare an int8 matrix with the expected one; print the first few differences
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

int main(void)
{
    printf("\nattention accelerator: Q = X Wq^T\n");

    for (int i = 0; i < ATTN_N; i++)
        for (int j = 0; j < ATTN_D; j++) q[i][j] = 0x55;    // not a plausible result

    if (acc_gemm(&attn_x[0][0], &attn_wq[0][0], ATTN_N, ATTN_D, ATTN_D,
                 ATTN_Q_MULT, ATTN_Q_SHIFT, &q[0][0], 0)) {
        printf("FAIL: accelerator error or timeout\n");
        return 1;
    }
    printf("%lu instructions in %lu blocks, done after %lu polls\n",
           (unsigned long)acc_n_insts, (unsigned long)acc_n_blocks, (unsigned long)acc_n_polls);

    int errors = check_i8("Q", &q[0][0], &attn_expected_q[0][0], ATTN_N, ATTN_D);
    printf("Q row 0: %d %d %d %d ...\n", q[0][0], q[0][1], q[0][2], q[0][3]);
    printf(errors ? "FAIL\n" : "PASS\n");
    return 0;
}
