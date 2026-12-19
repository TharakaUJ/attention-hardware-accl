// Handwritten digits sent from the PC (hardware/soc/gui/mnist_gui.py) over the JTAG UART.
//
//   board -> PC   READY
//   PC -> board   IMG <1568 hex digits: the 28x28 pixels, 0..255, row by row>
//   board -> PC   RESULT <digit> <10 logits x 1000> <total us> <attention us>
//                 or ERROR <reason>
// The network is the same as the demo's (sw/mnist/vit.c, attention on the accelerator).
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cycles.h"
#include "vit.h"

static char line[2 * 28 * 28 + 16];
static uint8_t im[28][28];

static int hex(char c)
{
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10
         : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}

// "IMG <hex>" -> im; 0, or -1 if the line is not an image
static int parse(const char *s)
{
    if (strncmp(s, "IMG ", 4)) return -1;
    s += 4;
    for (int i = 0; i < 28 * 28; i++) {
        int hi = hex(s[2 * i]), lo = hex(s[2 * i + 1]);
        if (hi < 0 || lo < 0) return -1;
        im[i / 28][i % 28] = (uint8_t)(hi << 4 | lo);
    }
    return 0;
}

int main(void)
{
    if (vit_setup()) { printf("ERROR accelerator setup\n"); return 1; }
    printf("READY\n");

    while (fgets(line, sizeof line, stdin)) {
        if (line[0] == '\n' || line[0] == '\r') continue;
        if (parse(line)) { printf("ERROR expected IMG and 1568 hex digits\n"); continue; }

        float logits[10];
        uint32_t acc = 0, t0 = cycles();
        int d = vit_classify(im, logits, &acc);
        uint32_t total = cycles() - t0;
        if (d < 0) { printf("ERROR accelerator\n"); continue; }

        printf("RESULT %d", d);
        for (int c = 0; c < 10; c++) printf(" %ld", (long)(logits[c] * 1000.0f));
        printf(" %lu %lu\n", (unsigned long)(total / 50), (unsigned long)(acc / 50));
    }
    return 0;
}
