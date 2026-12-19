// Handwritten digits on the FPGA: the first MNIST_IMAGES test images through the tiny ViT
// (vit.c, attention on the accelerator), each printed as text with the board's answer and
// the Python model's answer.
#include <stdint.h>
#include <stdio.h>

#include "cycles.h"
#include "mnist_data.h"
#include "vit.h"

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

int main(void)
{
    printf("\nhandwritten digits: tiny ViT on the Nios V, attention on the accelerator\n");
    if (vit_setup()) { printf("FAIL: accelerator setup\n"); return 1; }

    int right = 0, same = 0;
    for (int i = 0; i < MNIST_IMAGES; i++) {
        float logits[10];
        uint32_t acc = 0, t0 = cycles();
        int d = vit_classify(images[i], logits, &acc);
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
