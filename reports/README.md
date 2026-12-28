# Attention accelerator: reports

Measured results. For how the design works, see the [architecture](../docs/architecture.md) and
the [design decisions](../docs/design-decisions.md).

Generated with `make -C hardware/soc reports` (needs a compiled FPGA image and the DE2-115 on
the USB-Blaster). Snapshot of 2026-12-19, 16 x 16 systolic array.

| File | What |
|---|---|
| `accuracy.txt` | int8 model (`model/attn_int8.py`) against the float64 golden of the trained model |
| `simulation.txt` | every testbench in `hardware/tests`, in iverilog and Verilator |
| `fpga_resources.txt` | Quartus fit summary and the accelerator's modules |
| `fpga_timing.txt` | Fmax and setup / hold slack, slow 85 C corner |
| `board_demo.txt` | `make demo` on the DE2-115: 8 test cases, cycle counts |
| `mnist_accuracy.txt` | the whole tiny ViT on the 10,000 MNIST test images |
| `mnist_demo.txt` | `make demo APP=mnist` on the DE2-115: 20 handwritten digits |

## Summary

**Function**: single-head attention, 16 tokens x 64 features, int8 with int32 accumulation,
`O = softmax(Q K^T / 8) V`. Every GEMM, the requantization and the softmax run on the
accelerator; the Nios V packs the input and unpacks the output.

**Correctness**
- Board: all 8 test cases (5 trained, 3 random) match the Python model bit for bit in
  Q, K, V, S, P and O.
- Simulation: 32 of 32 runs pass (16 testbenches x 2 simulators), including the full attention
  on the 16 x 16 accelerator (`attn16`).
- Accuracy of the int8 model against float: mean error 3.9 - 5.8 % of the mean |O|.

**Handwritten digits** (the whole tiny ViT, attention on the accelerator)
- 10,000 MNIST test images: 97.69 % with float attention, **97.67 % with the accelerator's
  int8 attention** (same prediction for 99.73 %).
- Board: **20 of 20** test digits correct, each the same as the Python model. About 7.6 s
  per image: the attention takes 1.1 ms, the rest is software floating point on the Nios V/m
  (patch embedding, LayerNorms, MLP, classifier).
- Your own digits: `make -C hardware/soc gui` opens a page where you draw a digit (or pick a
  test image); the board classifies it and its answer is shown next to the Python model's.

**Speed** (50 MHz, one attention)

| | Cycles | Time | vs software |
|---|---|---|---|
| Nios V/m, plain C | 65.5 M | 1.31 s | 1x |
| Accelerator 16 x 16 | 55.5 k | 1.11 ms | **~1170x** |
| of which the accelerator is busy | 18.9 k | 0.38 ms | |

**FPGA** (Cyclone IV E EP4CE115, whole system)

| | Used | Of device |
|---|---|---|
| Logic elements | 55,855 | 49 % |
| Registers | 37,973 | 33 % |
| Memory bits | 2.1 M | 53 % (256 KB RAM) |
| 9-bit multipliers | 298 | 56 % |
| Fmax | 51.79 MHz | 50 MHz needed (+0.69 ns slack) |
