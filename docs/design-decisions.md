# Design decisions

## Start at 4 x 4, then move to 16 x 16

The first version used a 4 x 4 array, to test and validate the whole path with something small:
Python model, RTL, Nios V system and board. Once it matched the model on the board, the array
grew to 16 x 16.

**Why 16:** it matches the 16 tokens and divides the 64 features evenly. It uses about half of
the FPGA's multipliers, and beyond this size loading data would be the limit, not multiplying.

**Cost:** the whole system went from 20,261 to 55,855 logic elements, and Fmax fell from
60.19 to 51.79 MHz.

## Start with an AXI slave, then add an AXI master

The first interface was only an AXI4-Lite slave. The activation, weight and result buffers were
mapped into the CPU's address space, so the processor wrote every operand, set the start bit and
read every result itself.

**Why start there:** a slave is much simpler than a master, and it let the matrix multiply be
tested early, with nothing but register reads and writes.

**Why move on:** the processor had to copy every word. An AXI4 master now lets the accelerator read
and write RAM itself, in bursts. The slave is still there, but only for control: start, status, and
the address and length of the program.

**Cost:** the master is one of the larger blocks, 13,102 logic cells.

## Separate units behind common interfaces

The GEMM, quantizer and softmax do not know about AXI, instructions or each other's control. Each
one has buffers that can be written or read as 32-bit words, and the same handshake: a one-cycle
`start`, then `busy` until the result is ready. The controller decides what runs, and the memory
interface connects the buffers to the AXI master.

**Why:** a unit can be built and tested alone, then connected. The softmax was added this way: a new
unit with its own testbench first, then three new instructions. The GEMM, quantizer and AXI
modules did not change.

**It also made the array size a parameter.** The step to 16 x 16 did need a few modules generalised,
because some had assumed 4 x 4 tiles. Now both sizes are built from the same source, and both are
covered by testbenches.

The steps for adding a unit, and what can be changed today, are in the
[architecture](architecture.md#changing-and-extending-the-design).

## int8 values with int32 sums

Weights and activations are symmetric int8, and each stage is scaled back to int8. S stays int32
because the softmax takes it directly.

**Cost:** the attention output differs from float by 3.9 to 5.8 % on average, but MNIST accuracy
only drops from 97.69 to 97.67 %.

## The Python model defines the right answer

[`model/attn_int8.py`](../model/attn_int8.py) uses only the integer arithmetic the hardware
uses, including the rounding. The C code and the RTL are checked against it for exact equality,
so there is no error tolerance that could hide a bug.

## An output-stationary array

Each PE keeps its own int32 sum, so only int8 values move between PEs, and a long multiply is just
several GEMMs with `accumulate` set.

**Cost:** each GEMM waits for the array to fill and drain, 49 cycles for 16 steps of input, and
both tiles are loaded again for every GEMM. See [future work](future-work.md).

## A small instruction set

The controller runs programs from memory instead of having the attention built in as a fixed
sequence. The same hardware handles any tiled matrix multiply, and new units were added as new
instructions: requantize first, then softmax.

All six steps of the attention are just programs written by the C driver. A different matrix
multiply size or order of operations needs a new program, not a new FPGA image. The exception is the
softmax, whose row length is fixed when the image is built.

**Cost:** instructions run strictly one at a time. This keeps the control simple, since a load can
never overwrite a tile in use, but the units also never overlap.

## Programs that fetch themselves

The instruction buffer holds only 16 instructions, but a program can be any length. The driver
splits it into blocks and ends each full block with a `FETCH`, which holds the address and length
of the next one. The accelerator loads that block over the current one and continues from its first
instruction.

**Why:** the processor starts a program once and is not needed again until it is done. The Q program,
for example, is 57 instructions in 4 blocks and still takes a single start.

**Cost:** one slot in each full block goes to the `FETCH`, and the accelerator does no other work
while the next block loads.

## Softmax in hardware

The softmax first ran in C. After the driver was improved, it was the largest part of the time
left: 354,000 of 594,000 cycles. The hardware unit brought it down to about 3,000.

It handles one element at a time, with a 256-entry table for the exponential and one division per
row. That is slow for a softmax unit but small, 1,972 logic cells.

## Build programs once, keep tiles as tiles

The first driver rebuilt the programs and rearranged every matrix for each multiply, and the
accelerator was busy for only 8.5 % of the time. Now the programs are built once and matrices stay
in tile form between stages. Computing Kᵀ directly, and reading the V tiles in transposed order,
removes the separate transposes.

## A three-stage quantizer

Rounding, shifting and clamping in one cycle limited the system to 44.1 MHz, below the 50 MHz
clock. Splitting that step in two raised it to 61.88 MHz (at 4 x 4) for one extra cycle per tile.

## Buffers in registers

The tile, result and instruction buffers are flip-flops, so a whole tile can be read at once.

**Cost:** a lot of logic. The result buffer alone is 8,192 registers.
Moving buffers to block RAM is in [future work](future-work.md).

## How the speed improved

One attention, measured on the board at 50 MHz:

| Version | Cycles | Time | vs software |
|---|---|---|---|
| Plain C on the Nios V/m | 65.5 M | 1.31 s | 1x |
| 4 x 4 array, first driver, softmax in C | 2.05 M | 41 ms | 32x |
| Programs built once, matrices kept as tiles | 594 k | 11.9 ms | 110x |
| Softmax in hardware | 234 k | 4.7 ms | 280x |
| 16 x 16 array | 55.5 k | 1.11 ms | 1170x |

The first and last rows are in [`reports/`](../reports/README.md). The middle ones are from
development notes and have no saved report.
