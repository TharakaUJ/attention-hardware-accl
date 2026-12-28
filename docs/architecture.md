# Architecture

The accelerator runs small programs from memory. The CPU only starts a program and waits for it.

- [Blocks](#blocks)
- [GEMM](#gemm)
- [Quantizer](#quantizer)
- [Softmax](#softmax)
- [Instruction set](#instruction-set)
- [Registers](#registers)
- [Memory map](#memory-map)
- [How one attention runs](#how-one-attention-runs)
- [Changing and extending the design](#changing-and-extending-the-design)

## Blocks

![Block diagram of the accelerator in the 4 x 4 configuration](images/attention_accelerator_blocks.svg)

*The 4 x 4 configuration, which is where the design started and is still the default of the
RTL parameters. The board uses `ARRAY_SIZE = 16`: the blocks are the same, the buses are wider.*

| Block | Source | Job |
|---|---|---|
| `axi4_lite_slave` | [`rtl/axi/`](../hardware/rtl/axi/axi4_lite_slave.sv) | control and status registers for the CPU |
| `controller` | [`rtl/controller/`](../hardware/rtl/controller/controller.sv) | fetches and executes instructions, one at a time |
| `instruction_buffer` | [`rtl/controller/`](../hardware/rtl/controller/instruction_buffer.sv) | 32 words = 16 instructions |
| `axi4_master` | [`rtl/axi/`](../hardware/rtl/axi/axi4_master.sv) | moves 32-bit words between RAM and the buffers, in bursts of up to 16 |
| `unified_memory_interface` | [`rtl/controller/`](../hardware/rtl/controller/unified_memory_interface.sv) | maps buffer word numbers to the buffers |
| `gemm` | [`rtl/gemm/`](../hardware/rtl/gemm/gemm.sv) | tile buffers, systolic array and result buffer |
| `quantizer` | [`rtl/quantizer/`](../hardware/rtl/quantizer/quantizer.sv) | int32 results to int8 |
| `softmax` | [`rtl/softmax/`](../hardware/rtl/softmax/softmax.sv) | int32 scores to int8 probabilities |

What changes with the array size:

| | 4 x 4 | 16 x 16 (board) |
|---|---|---|
| Processing elements | 16 | 256 |
| int8 tile (`LOAD_ACT`, `LOAD_WGT`, `STORE_Q`) | 4 words | 64 words |
| int32 tile (`STORE`) | 16 words | 256 words |
| Rows per `SOFTMAX` | 4 | 1 |

## GEMM

Computes `C = A Bᵀ` on square tiles, int8 x int8 with int32 accumulation. The array is
**output-stationary**: activations move right, weights move down, and each processing element
(PE) keeps its own sum. Larger matrices are built from tiles: with the `accumulate` bit set,
a GEMM adds to the previous result.

![Two by two systolic array](images/attention_systolic_array_2x2.svg)

*The array elaborated at 2 x 2, to show how the PEs connect.*

![RTL of one processing element](images/attention_pe_rtl.svg)

*One PE: a multiplier, an accumulator, and registers that pass the operands on.*

The operands enter skewed, one cycle later per row and column, so matching values meet in the
right PE:

![Waveform of the 4 x 4 array](images/systolic_array_4x4.svg)

*Simulation of the 4 x 4 array. The bottom rows are the sums on the diagonal.*

One GEMM keeps the unit busy for `3T + 1` cycles, where `T` is the array size: 49 on the board.

## Quantizer

Scales the int32 results back to int8, with parameters taken from the instruction:

```
r   = (acc * multiplier + half) >> shift      round half up; half = 2^(shift-1), or 0 if shift = 0
out = clamp(r + zero_point, low, 127)         low = -128, or zero_point with ReLU
```

It handles 4 values per cycle through three pipeline stages: 66 cycles for a 16 x 16 tile.

The waveform shows a whole program on the 4 x 4 configuration: fetch, two loads, GEMM,
requantize, store.

![Waveform of a GEMM and requantize program](images/attention_gemm_requant.svg)

## Softmax

Integer arithmetic only, the same as `softmax_fixed()` in
[`model/attn_int8.py`](../model/attn_int8.py). For each row:

```
y = max(S) - S
t = (y * multiplier + half) >> shift          8 fraction bits
e = EXP_TABLE[t & 255] >> (t >> 8)            256-entry table of 2^-f; 0 when t >> 8 is 16 or more
r = (127 << 24) / sum(e)                      one division per row
P = (e * r + 2^23) >> 24                      0..127
```

It works on one element at a time and takes `7 * 16 + 31 = 143` cycles for a row of 16.

![Waveform of a softmax program](images/attention_softmax.svg)

*The 4 x 4 configuration, where each `SOFTMAX` handles four rows.*

## Instruction set

An instruction is two 32-bit words. Word 0 bits [31:28] are the opcode. Word 1 is a byte address
for the loads, stores and `FETCH`, and the multiplier for `REQUANT` and `SOFTMAX`.

| Opcode | Name | What it does | Other fields in word 0 |
|---|---|---|---|
| 0 | `HALT` | end the program | |
| 1 | `LOAD_ACT` | RAM to activation tile (A) | |
| 2 | `LOAD_WGT` | RAM to weight tile (B) | |
| 3 | `GEMM` | multiply the two tiles | [27] accumulate |
| 4 | `STORE` | int32 result to RAM | |
| 5 | `FETCH` | load the next block of instructions and continue there | [7:0] length in words |
| 6 | `REQUANT` | int32 result to int8 | [27] ReLU, [15:8] zero point, [5:0] shift |
| 7 | `STORE_Q` | int8 result to RAM | |
| 8 | `LOAD_SM` | RAM to softmax input | |
| 9 | `SOFTMAX` | run the softmax | [5:0] shift |
| 10 | `STORE_P` | softmax output to RAM | |

Programs longer than the buffer are split into blocks, and every block but the last ends with
`FETCH`:

```mermaid
flowchart LR
    CPU["CPU: one start"] --> B0
    B0["Block 0<br/>15 instructions<br/>FETCH block 1"] --> B1["Block 1<br/>15 instructions<br/>FETCH block 2"] --> B2["Last block<br/>remaining instructions<br/>HALT"] --> D["done"]
```

The accelerator follows this chain by itself, so the CPU starts a program only once
([why](design-decisions.md#programs-that-fetch-themselves)). A bad opcode,
bad length, shift of 63, failed AXI transfer or missing `HALT` ends the program with an error.

## Registers

At `0x0006_0000` on the board.

| Offset | Name | Access | Bits |
|---|---|---|---|
| `0x00` | `CTRL` | write | [0] start |
| `0x04` | `STATUS` | read | [0] busy, [1] done, [2] error |
| `0x08` | `INST_ADDR` | read/write | byte address of the first instruction block |
| `0x0C` | `INST_LEN` | read/write | length of that block in words |

Starting, or changing the address or length, while a program runs returns an AXI error.

## Memory map

| Address | What |
|---|---|
| `0x0000_0000` | 256 KB on-chip RAM: code, data and accelerator tiles |
| `0x0004_0000` | CPU debug module |
| `0x0005_0000` | machine timer |
| `0x0005_0100` | JTAG UART |
| `0x0005_0200` | system ID |
| `0x0006_0000` | accelerator registers |

The accelerator's AXI master sees only the RAM, at the same addresses as the CPU. The system is
described in [`soc_system.tcl`](../hardware/soc/soc_system.tcl).

## How one attention runs

The driver ([`acc.c`](../hardware/soc/sw/attention/acc.c),
[`attn.c`](../hardware/soc/sw/attention/attn.c)) packs the weights and builds the programs once.
For each input it packs X, runs six programs and unpacks O:

| Program | Computes | Instructions | Cycles |
|---|---|---|---|
| Q | `X Wqᵀ` | 57 | 4,362 |
| Kᵀ | `Wk Xᵀ` | 57 | 4,360 |
| V | `X Wvᵀ` | 57 | 4,361 |
| S | `Q Kᵀ` (stays int32) | 14 | 1,336 |
| P | `softmax(S)` | 49 | 3,117 |
| O | `P V` | 21 | 1,639 |

Packing X takes another 28,414 cycles and unpacking O 8,479, both on the CPU. Cycles are from the
last case in [`board_demo.txt`](../reports/board_demo.txt).

## Changing and extending the design

**In software, with the same FPGA image:**

- Matrix sizes: `acc_build_gemm()` takes the number of tiles in each direction. Dimensions must be
  multiples of the tile size, so pad smaller ones with zeros.
- Order of operations, scaling factors, zero point and ReLU: all are set by the program.

**In hardware, with parameters of [`accelerator.sv`](../hardware/rtl/accelerator.sv):**

| Parameter | Default | Board | What it sets |
|---|---|---|---|
| `ARRAY_SIZE` | 4 | 16 | size of the systolic array and of the tiles |
| `SM_COLS` | 16 | 16 | length of a softmax row, which is the number of tokens |
| `QUANT_LANES` | 4 | 4 | values requantized per cycle |
| `INST_BUFFER_SIZE` | 32 | 32 | instruction buffer, in words |
| `MAX_BURST` | 16 | 16 | longest AXI burst, in words |

`ARRAY_SIZE` is tested at 4 and 16. Other sizes have no testbench yet, and `SM_COLS` must be a
multiple of it. The C driver has matching constants in
[`acc.h`](../hardware/soc/sw/attention/acc.h) (`ACC_T`, `ACC_SM_COLS`, `ACC_BLOCK_WORDS`), which must
be changed together with the hardware.

**What is fixed:** int8 inputs, int32 sums, a square array and a 32-bit memory bus.

**To add a new unit**, for example another activation function:

1. Write the unit with word-wide buffers and the `start` / `busy` handshake, and test it alone.
2. Give its buffers a place in `unified_memory_interface.sv`.
3. Add its opcodes to `controller.sv`: usually a load, a run and a store.
4. Connect it in `accelerator.sv` and add its files to the file lists.
5. Add a function to the C driver that writes the new instructions.
