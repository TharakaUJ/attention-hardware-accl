// Handwritten digits on the FPGA: the whole tiny ViT, the attention on the accelerator.
//
//   image 28x28 -> 16 patches of 7x7 -> Linear(49 -> 64) + pos        Nios V, float
//   -> LayerNorm -> X int8 -> attention -> O int8                       accelerator
//   -> residual -> LayerNorm -> MLP (GELU) -> residual
//   -> LayerNorm -> mean over tokens -> Linear(64 -> 10) -> digit       Nios V, float
//
// Same model as model/vit_mnist.py; data from model/gen_mnist_data.py. The Nios V/m has no
// FPU, so the float layers run in software floating point. The three big weight matrices
// are stored as bfloat16 (the top half of a float) to fit in the RAM; bf() widens them.
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "attn.h"
#include "cycles.h"
#include "mnist_data.h"

#define N  ATTN_TOKENS                // 16 tokens
#define D  ATTN_FEATURES              // 64 features
#define H  128                        // MLP hidden size
#define P  7                          // patch size

static float  x[N][D];                // the residual stream
static float  h[N][D];
static float  hid[H];
static float  px[N][P * P];           // the image as 16 patches, pixels in [0, 1]
static int8_t xq[N][D], o8[N][D];

static inline float bf(uint16_t b)    // bfloat16 -> float: the low 16 bits are zero
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static void layer_norm(float in[N][D], const float *g, const float *b, float out[N][D])
{
    for (int t = 0; t < N; t++) {
        float m = 0, v = 0;
        for (int j = 0; j < D; j++) m += in[t][j];
        m /= D;
        for (int j = 0; j < D; j++) v += (in[t][j] - m) * (in[t][j] - m);
        float r = 1.0f / sqrtf(v / D + 1e-5f);
        for (int j = 0; j < D; j++) out[t][j] = (in[t][j] - m) * r * g[j] + b[j];
    }
}

static int8_t to_int8(float v)       // round to nearest even, as numpy's rint
{
    float q = rintf(v / SX);
    return (int8_t)(q > 127 ? 127 : q < -127 ? -127 : q);
}

// Print the digit as 14 lines of text (2 x 2 pixels per character)
static void show(const uint8_t im[28][28])
{
    for (int r = 0; r < 28; r += 2) {
        printf("    ");
        for (int c = 0; c < 28; c++) {
            int v = im[r][c] + im[r + 1][c];
            putchar(v > 300 ? '#' : v > 100 ? '+' : v > 30 ? '.' : ' ');
        }
        putchar('\n');
    }
}

static int classify(const uint8_t im[28][28], float logits[10], uint32_t *cyc_acc)
{
    // patches: token t = patch (t / 4, t % 4), pixels row by row, scaled to [0, 1]
    for (int t = 0; t < N; t++)
        for (int k = 0; k < P * P; k++)
            px[t][k] = im[(t / 4) * P + k / P][(t % 4) * P + k % P] / 255.0f;

    // patch embedding + position
    for (int t = 0; t < N; t++)
        for (int j = 0; j < D; j++) {
            float s = embed_b[j] + pos[t][j];
            for (int k = 0; k < P * P; k++) s += bf(embed_w[j][k]) * px[t][k];
            x[t][j] = s;
        }

    // attention on the accelerator: X = LayerNorm(x) as int8, O back to float
    layer_norm(x, norm1_g, norm1_b, h);
    for (int t = 0; t < N; t++)
        for (int j = 0; j < D; j++) xq[t][j] = to_int8(h[t][j]);
    laps_t l;
    if (attn_run(&xq[0][0], &o8[0][0], &l)) return -1;
    *cyc_acc = lap_total(&l);
    for (int t = 0; t < N; t++)
        for (int j = 0; j < D; j++) x[t][j] += o8[t][j] * SO;

    // MLP: x += W2 GELU(W1 LayerNorm(x) + b1) + b2
    layer_norm(x, norm2_g, norm2_b, h);
    for (int t = 0; t < N; t++) {
        for (int i = 0; i < H; i++) {
            float s = mlp1_b[i];
            for (int j = 0; j < D; j++) s += bf(mlp1_w[i][j]) * h[t][j];
            hid[i] = 0.5f * s * (1.0f + erff(s * 0.70710678f));
        }
        for (int j = 0; j < D; j++) {
            float s = mlp2_b[j];
            for (int i = 0; i < H; i++) s += bf(mlp2_w[j][i]) * hid[i];
            x[t][j] += s;
        }
    }

    // LayerNorm, mean over the tokens, classifier
    layer_norm(x, normo_g, normo_b, h);
    int best = 0;
    for (int c = 0; c < 10; c++) {
        float s = head_b[c];
        for (int j = 0; j < D; j++) {
            float m = 0;
            for (int t = 0; t < N; t++) m += h[t][j];
            s += head_w[c][j] * (m / N);
        }
        logits[c] = s;
        if (s > logits[best]) best = c;
    }
    return best;
}

int main(void)
{
    printf("\nhandwritten digits: tiny ViT on the Nios V, attention on the accelerator\n");
    attn_params_t prm = {
        &wq_i8[0][0], &wk_i8[0][0], &wv_i8[0][0],
        ATTN_Q_MULT, ATTN_K_MULT, ATTN_V_MULT, ATTN_O_MULT, SM_MULT,
        ATTN_Q_SHIFT, ATTN_K_SHIFT, ATTN_V_SHIFT, ATTN_O_SHIFT, SM_SHIFT,
    };
    if (attn_setup(&prm, 0)) { printf("FAIL: accelerator setup\n"); return 1; }

    int right = 0, same = 0;
    for (int i = 0; i < MNIST_IMAGES; i++) {
        float logits[10];
        uint32_t acc = 0, t0 = cycles();
        int d = classify(images[i], logits, &acc);
        uint32_t total = cycles() - t0;
        if (d < 0) { printf("FAIL: accelerator error\n"); return 1; }

        printf("\nimage %d, label %d\n", i, labels[i]);
        show(images[i]);
        printf("  FPGA says %d %s   (Python says %d; %lu ms, of which accelerator %lu us)\n",
               d, d == labels[i] ? "- correct" : "- WRONG", python_pred[i],
               (unsigned long)(total / 50000), (unsigned long)(acc / 50));
        right += d == labels[i];
        same += d == python_pred[i];
    }
    printf("\n%d of %d digits correct; same as the Python model for %d of %d\n",
           right, MNIST_IMAGES, same, MNIST_IMAGES);
    return 0;
}
