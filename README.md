# attention-hardware-accl

An int8 attention accelerator for a Nios V system on the Terasic DE2-115 (Cyclone IV E
EP4CE115). It runs the single-head attention of a tiny vision transformer trained on MNIST,
`O = softmax(Q K^T / 8) V` for 16 tokens of 64 features: every matrix multiply, the
requantization and the softmax happen on the accelerator. The Nios V sends it short programs.

On the board, one attention takes 1.1 ms, against 1.31 s in plain C on the Nios V (about
1170x). It matches the Python model bit for bit. With the rest of the network on the CPU, the
board recognises handwritten digits, and you can draw your own in the browser (`make gui`).

## Architecture

```
Nios V/m ──AXI4-Lite──▶ registers ─▶ controller ─▶ instruction buffer (32 words)
   │                                     │
  RAM 256 KB ◀──────AXI4 master──────────┤ unified memory interface
                                         ├─▶ GEMM: 16 x 16 output-stationary systolic array,
                                         │        int8 x int8 -> int32, C = A B^T by tiles
                                         ├─▶ quantizer: int32 -> int8 (multiply, shift, round)
                                         └─▶ softmax: max, exp from a 256-entry table, divide
```

Instructions: `LOAD_ACT`, `LOAD_WGT`, `GEMM` (optionally accumulate), `STORE`, `REQUANT`,
`STORE_Q`, `LOAD_SM`, `SOFTMAX`, `STORE_P`, `FETCH` (next 16-instruction block), `HALT`.
The C driver (`hardware/soc/sw/attention/acc.c`) builds the programs once; the attention is
six programs (Q, K^T, V, S, P, O) with every matrix kept in tile form between them.

## Layout

| Path | What |
|---|---|
| `model/` | Python reference: int8 attention (`attn_int8.py`), the whole ViT (`vit_mnist.py`), generators for test vectors and C headers |
| `data/` | trained attention weights, test cases, the whole ViT (`vit_mnist.npz`) |
| `hardware/rtl/` | the accelerator in SystemVerilog |
| `hardware/tb/`, `hardware/tests/` | testbenches and their file lists |
| `hardware/soc/` | the Nios V system, the board programs (`sw/`) and the digit GUI (`gui/`) |
| `hardware/scripts/` | Quartus scripts, `reports.sh` |
| `reports/` | results: accuracy, simulation, FPGA resources and timing, board runs |

## Running it

Tools: Quartus Prime Lite 25.1 with Nios V, Icarus Verilog and/or Verilator, Python 3 with
numpy. The MNIST test set is read from the folder set by `MNIST` in `model/vit_mnist.py`.

```sh
make sim_all SIM=iverilog              # every testbench (also SIM=verilator)
make run TEST=attn16                   # one: the whole attention on the 16 x 16 accelerator

make -C hardware/soc sof               # build the FPGA image
make -C hardware/soc demo              # 8 attention test cases on the board, checked, timed
make -C hardware/soc demo APP=mnist DEMO_SECS=200   # 20 MNIST digits on the board
make -C hardware/soc gui               # draw a digit in the browser, the board recognises it
make -C hardware/soc reports           # regenerate reports/
```

`make -C hardware/soc help` lists the other targets. Only one program can use the JTAG UART at
a time, so close any `juart-terminal` before `demo` or `gui`.

## Results

| | |
|---|---|
| Attention on the board | 55.5 k cycles = 1.11 ms at 50 MHz (software: 65.5 M cycles, 1.31 s) |
| Correctness | 8 of 8 test cases bit-exact on the board; 32 of 32 simulation runs pass |
| MNIST, 10,000 test images | 97.69 % with float attention, 97.67 % with the accelerator's int8 attention |
| MNIST on the board | 20 of 20 correct, same as Python; ~7.6 s per image (the non-attention layers run in software float on the Nios V/m) |
| FPGA | 55,855 LE (49 %), 298 9-bit multipliers, 2.1 Mbit memory; Fmax 51.79 MHz |

Details in [`reports/README.md`](reports/README.md).
