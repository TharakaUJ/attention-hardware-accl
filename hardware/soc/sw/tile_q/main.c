// Run one real tile of the trained attention on the accelerator:
//     Q[0:4, 0:4] = REQUANT(X Wq^T)          (case 0, see model/gen_tile_test.py)
// and compare with the Python model. Same program as the tb_tile_q simulation, but
// built here at run time, the way the full attention will be.
#include <stdint.h>
#include <stdio.h>

#include "system.h"
#include "tile_q_data.h"

// ---------------- accelerator registers (hardware/rtl/axi/axi4_lite_slave.sv) ----------------
#define ACC_REG(off)   (*(volatile uint32_t *)(ACC_BASE + (off)))
#define ACC_CTRL       ACC_REG(0x00)   // bit 0: start
#define ACC_STATUS     ACC_REG(0x04)   // bit 0 busy, bit 1 done, bit 2 error (sticky until start)
#define ACC_INST_ADDR  ACC_REG(0x08)   // byte address of the first program block
#define ACC_INST_LEN   ACC_REG(0x0C)   // its length in words

// ---------------- instructions (hardware/rtl/controller/controller.sv) ----------------
enum { OP_HALT, OP_LOAD_ACT, OP_LOAD_WGT, OP_GEMM, OP_STORE, OP_FETCH, OP_REQUANT, OP_STORE_Q };

#define BLOCK_WORDS  32                      // the accelerator's instruction buffer
#define BLOCK_INSTS  (BLOCK_WORDS / 2 - 1)   // instructions per block, + 1 FETCH
#define MAX_INSTS    64
#define MAX_BLOCKS   ((MAX_INSTS + BLOCK_INSTS - 1) / BLOCK_INSTS)

typedef struct { uint32_t w0, w1; } inst_t;

static inst_t   body[MAX_INSTS];             // the program before splitting into blocks
static int      n_body;
static uint32_t prog[MAX_BLOCKS][BLOCK_WORDS];

static void emit(uint32_t op, uint32_t flag27, uint32_t low, uint32_t w1)
{
    body[n_body].w0 = (op << 28) | (flag27 << 27) | low;
    body[n_body].w1 = w1;
    n_body++;
}

static uint32_t addr(const volatile void *p) { return (uint32_t)(uintptr_t)p; }

// Split body[] into blocks of BLOCK_INSTS instructions, each ending with a FETCH of the
// next block. Returns the length in words of the first block (for INST_LEN).
static uint32_t link_blocks(void)
{
    int n_blocks = (n_body + BLOCK_INSTS - 1) / BLOCK_INSTS;
    uint32_t first_len = 0;
    for (int b = 0; b < n_blocks; b++) {
        int first = b * BLOCK_INSTS;
        int count = n_body - first < BLOCK_INSTS ? n_body - first : BLOCK_INSTS;
        uint32_t *w = prog[b];
        for (int i = 0; i < count; i++) {
            *w++ = body[first + i].w0;
            *w++ = body[first + i].w1;
        }
        if (b + 1 < n_blocks) {
            int next_count = n_body - (first + count);
            if (next_count > BLOCK_INSTS) next_count = BLOCK_INSTS;
            uint32_t next_len = 2 * next_count + (b + 2 < n_blocks ? 2 : 0);
            *w++ = (OP_FETCH << 28) | next_len;
            *w++ = addr(prog[b + 1]);
        }
        if (b == 0) first_len = (uint32_t)(w - prog[0]);
    }
    return first_len;
}

// ---------------- the tile ----------------
static volatile uint32_t a_tiles[TILE_Q_KBLOCKS * 4];
static volatile uint32_t b_tiles[TILE_Q_KBLOCKS * 4];
static volatile uint32_t acc_out[16];        // STORE: int32 sums
static volatile uint32_t q_out[4];           // STORE_Q: int8 tile

int main(void)
{
    printf("\nattention accelerator: one Q tile\n");

    for (int i = 0; i < TILE_Q_KBLOCKS * 4; i++) {
        a_tiles[i] = tile_q_a[i];
        b_tiles[i] = tile_q_b[i];
    }
    for (int i = 0; i < 16; i++) acc_out[i] = 0xDEADBEEF;
    for (int i = 0; i < 4; i++)  q_out[i]   = 0xDEADBEEF;

    // 16 k-blocks accumulated, then STORE, REQUANT, STORE_Q
    n_body = 0;
    for (int kb = 0; kb < TILE_Q_KBLOCKS; kb++) {
        emit(OP_LOAD_ACT, 0, 0, addr(&a_tiles[4 * kb]));
        emit(OP_LOAD_WGT, 0, 0, addr(&b_tiles[4 * kb]));
        emit(OP_GEMM, kb > 0, 0, 0);
    }
    emit(OP_STORE,   0, 0, addr(acc_out));
    emit(OP_REQUANT, 0, TILE_Q_SHIFT, TILE_Q_MULT);     // zero point 0, no ReLU
    emit(OP_STORE_Q, 0, 0, addr(q_out));
    emit(OP_HALT,    0, 0, 0);
    uint32_t first_len = link_blocks();

    ACC_INST_ADDR = addr(prog[0]);
    ACC_INST_LEN  = first_len;
    ACC_CTRL      = 1;
    uint32_t status, polls = 0;
    do {
        status = ACC_STATUS;
        polls++;
    } while (!(status & 2) && polls < 1000000);

    printf("status 0x%lx after %lu polls\n", (unsigned long)status, (unsigned long)polls);
    if (!(status & 2)) { printf("FAIL: timeout\n"); return 1; }
    if (status & 4)    { printf("FAIL: accelerator error\n"); return 1; }

    int errors = 0;
    for (int i = 0; i < 16; i++)
        if (acc_out[i] != tile_q_expected_acc[i]) {
            printf("acc[%d][%d] = %ld, expected %ld\n", i / 4, i % 4,
                   (long)(int32_t)acc_out[i], (long)(int32_t)tile_q_expected_acc[i]);
            errors++;
        }
    for (int r = 0; r < 4; r++) {
        printf("Q row %d:", r);
        for (int c = 0; c < 4; c++) printf(" %4d", (int8_t)(q_out[r] >> (8 * c)));
        printf("%s\n", q_out[r] == tile_q_expected_q[r] ? "" : "   <- expected different");
        errors += q_out[r] != tile_q_expected_q[r];
    }
    printf(errors ? "FAIL: %d mismatches\n" : "PASS\n", errors);
    return 0;
}
