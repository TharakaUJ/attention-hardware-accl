// The tiny ViT for MNIST on the board: the float layers on the Nios V, the attention on the
// accelerator (see vit.c). Shared by the demo (main.c) and the GUI link (sw/mnist_live).
#pragma once
#include <stdint.h>

// Once: set up the accelerator with the trained attention weights. 0, or -1 on an error.
int vit_setup(void);

// Classify one 28x28 image (pixels 0..255). Fills logits[10] and *cyc_acc (cycles spent in
// the attention); returns the digit, or -1 on an accelerator error.
int vit_classify(const uint8_t im[28][28], float logits[10], uint32_t *cyc_acc);
