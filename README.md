# attention-hardware-accl

An int8 attention accelerator in SystemVerilog, running next to a Nios V processor on the
Terasic DE2-115 FPGA board (Cyclone IV E).

It computes the single-head attention of a tiny vision transformer trained on MNIST,
`O = softmax(Q Kᵀ / 8) V`, for 16 tokens of 64 features. Every matrix multiply, the
requantization and the softmax run in hardware. With the rest of the network on the CPU, the
board recognises handwritten digits, including ones you draw in the browser.

| | |
|---|---|
| **Speed** | one attention in 1.11 ms at 50 MHz, against 1.31 s in plain C on the Nios V (about 1170x) |
| **Correctness** | 8 of 8 test cases match the Python model bit for bit on the board |
| **MNIST accuracy** | 97.67 % with the int8 attention, 97.69 % in float (Python model, 10,000 test images) |
| **FPGA use** | 55,855 logic elements (49 %), 298 9-bit multipliers (56 %), Fmax 51.79 MHz |

A whole digit takes about 7.6 s on the board, because the other layers run in software
floating point on a CPU without a multiplier. All the results are in [`reports/`](reports/README.md).

## How it works

```mermaid
flowchart LR
    CPU["Nios V/m"]
    RAM[("256 KB RAM")]
    subgraph ACC["Accelerator"]
        REGS["AXI4-Lite registers"]
        CTRL["Controller +<br/>instruction buffer"]
        DMA["AXI4 master"]
        GEMM["GEMM<br/>16 x 16 systolic array"]
        QUANT["Quantizer<br/>int32 to int8"]
        SM["Softmax"]
    end
    CPU -- "start / status" --> REGS --> CTRL
    CPU <--> RAM
    RAM <--> DMA
    CTRL -. "controls" .-> DMA & GEMM & QUANT & SM
    DMA <--> GEMM
    GEMM --> QUANT --> DMA
    DMA <--> SM
```

1. The CPU writes short programs into RAM, once, and packs the input into 16 x 16 tiles.
2. For each program it writes the address and length to the accelerator and sets the start bit.
3. The accelerator fetches the instructions, loads tiles, multiplies, requantizes or applies
   the softmax, and stores the result back in RAM.
4. Six programs make one attention: Q, Kᵀ, V, S = Q Kᵀ, P = softmax(S), O = P V.

The design started with a 4 x 4 array to test and validate the idea, then moved to 16 x 16.

**Flexible:** the attention is not built into the hardware. Other matrix multiply sizes
and sequences of operations only need a new program.

**Modular:** the array size is a parameter, and each compute unit has the same simple interface, so
new ones can be [added](docs/architecture.md#changing-and-extending-the-design) without touching the
others.

## Documentation

| | |
|---|---|
| [Architecture](docs/architecture.md) | the blocks, instruction set, registers, memory map and waveforms |
| [Design decisions](docs/design-decisions.md) | what was chosen, why, what it costs, and how the speed improved |
| [Future work](docs/future-work.md) | where the time goes now and what to change next |
| [Reports](reports/README.md) | accuracy, simulation, FPGA resources, timing and board runs |

## Getting started

**Simulation** needs Icarus Verilog or Verilator:

```sh
make sim_all SIM=iverilog      # every testbench (or SIM=verilator)
make run TEST=attn16           # one testbench: the whole attention on the 16 x 16 accelerator
```

**The board** needs Quartus Prime Lite 25.1 with Nios V, and a DE2-115 on the USB-Blaster:

```sh
make -C hardware/soc sof                            # build the FPGA image
make -C hardware/soc demo                           # 8 attention cases, checked and timed
make -C hardware/soc demo APP=mnist DEMO_SECS=200   # 20 MNIST digits
make -C hardware/soc gui                            # draw a digit in the browser
```

`make -C hardware/soc help` lists the other targets. Only one program can use the JTAG UART at
a time, so close any `juart-terminal` before `demo` or `gui`.

**The Python model and the GUI** need Python 3 with numpy and the MNIST test files. Set
`MNIST` in [`model/vit_mnist.py`](model/vit_mnist.py) to the folder that holds them.

## Repository layout

| Path | What |
|---|---|
| `model/` | Python reference (`attn_int8.py`, `vit_mnist.py`) and generators for test vectors and C headers |
| `data/` | trained weights and test cases |
| `hardware/rtl/` | the accelerator |
| `hardware/tb/`, `hardware/tests/` | testbenches and their file lists |
| `hardware/soc/` | the Nios V system, the board programs (`sw/`) and the digit GUI (`gui/`) |
| `hardware/scripts/` | Quartus scripts and `reports.sh` |
| `docs/` | architecture, design decisions, future work |
| `reports/` | measured results |

## License

[MIT](LICENSE)
