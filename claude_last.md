 can you finish this project. test everything. I just want a back up finished project in case I wont finish it by deadline.
  it has to fot inside a DE2-115. test well. be clean. make the files managable size. if you have questions ask. try to be simple and use a opensource processor, the accelartor just supports it.

I'll start by reading the memory notes and exploring the repo to see where the project stands.

  Read 1 file, listed 1 directory, ran 5 shell commands

Now let me check what tooling is installed (simulators, synthesis, RISC-V toolchain, Quartus).

  Ran 4 shell commands

The repo has trained-model code and exported vectors but no rtl/ or tb/ yet, and no simulators or RISC-V compiler are installed. I'm checking whether I can build them in user space, since I don't have root. · summary

  Ran 1 shell command

❯ use the 100.76.229.14 server with no_passwd.pub key if needed

I'm going to locate the no_passwd key's file and check whether the training server at 100.76.229.14 has EDA tools like Quartus that this sandbox lacks. · summary

  Searched for 1 pattern, listed 1 directory

The SSH config and known_hosts are already set for the server, so I'm running a read-only probe for EDA tools, a RISC-V compiler, and free disk space. · summary

  Ran 1 shell command

The server already has iverilog and Verilator, and ~/altera_lite looks like a Quartus Lite install, so I'm checking that directory for a real DE2-115 fit report. · summary

  Ran 1 shell command

Quartus Prime Lite 25.1 is on the server, and I'm checking whether the Cyclone IV E device data is installed and whether a RISC-V GCC exists under riscfree/build_tools. · summary

  Ran 1 shell command

The server has Quartus Prime Lite 25.1, a riscv32 gcc, iverilog and Verilator, so I can run real DE2-115 synthesis and timing. I'm checking a few more details before setting up a work area. · summary

  Ran 1 shell command

I'll edit locally and use the server only for builds and verification, with Quartus Lite for a real DE2-115 fit and timing report. First I'm checking that rsync works and setting up a sync-and-run helper in a scratch directory under /tmp. · summary

  Ran 1 shell command

rsync is available on both ends. I'm creating a helper script in the scratchpad, then starting a feature branch and committing the existing tiny-ViT code in small commits as your notes ask. · summary

  Made 1 scratchpad edit +30, ran 1 shell command

The server now has Quartus, iverilog and a RISC-V gcc, so I'm committing the existing tiny-ViT code in two small commits before starting the bit-exact Python reference model. · summary

  Ran 1 shell command

Git has no identity configured in this sandbox. I'll reuse the author recorded on your existing commit, passing it per-command instead of changing any git config.

  Ran 2 shell commands

Git is set up on branch soc-backup with two commits. Next I'm writing a bit-exact integer reference model of the RTL, cross-checked against the PyTorch float results. · summary

● Write(model/attn_ref.py)
Wrote 154 lines to model/attn_ref.py
"""
Bit-exact integer reference model of the attention accelerator.

This file is the *specification* of the hardware: every rounding, shift and table below is
reproduced exactly by the RTL, and the testbenches compare the RTL against this model.

    O = softmax(Q K^T / sqrt(64)) V      with  Q = X Wq^T,  K = X Wk^T,  V = X Wv^T

Data format
    X, W, Q, K, V, S, O   signed 16-bit Q4.12  (value = raw / 4096, range [-8, 8))
… +144 lines

  Ran 1 shell command

The model runs and lands within 1.2 LSB of float64 attention on random data. Next I'll measure the numerics against the real trained weights and the PyTorch golden from your earlier export before freezing them. · summary

  Ran 1 shell command

The hardware model lands within 1 LSB of the PyTorch golden with 87% bit-exact outputs, and my float64 reference matches PyTorch exactly, so the matrix layouts are right. I'm keeping 9 index bits and truncating division for the exp table, then writing the ROM and vector generators. · summary

● Write(model/gen_exp_rom.py)
Wrote 29 lines to model/gen_exp_rom.py
"""
Write the exp ROM used by rtl/attn/smx_exp.v.

    python model/gen_exp_rom.py            -> rtl/attn/exp_rom.hex

512 words of 27 bits, one hex word per line:  {T[u] (16 bit), slope[u] (11 bit)}  where
T[u] = round(2^15 * exp(-u/32)) and slope[u] = T[u] - T[u+1]  (see attn_ref.py).
"""

import argparse
… +19 lines

● Write(model/gen_vectors.py)
Wrote 97 lines to model/gen_vectors.py
"""
Generate the tracked test vectors in data/ from a trained TinyViT checkpoint.


    data/weights/wq.hex wk.hex wv.hex   4096 lines each: W[out][in], row-major, Q4.12
    data/case<n>/x.hex                  1024 lines: X [16][64], the attention input tokens
    data/case<n>/golden.hex             1024 lines: O [16][64] from the bit-exact model (RTL must match
    data/case<n>/golden_float.hex       1024 lines: O from float64 attention on the same X/W, rounded t
o Q4.12
    data/manifest.json                  per-case label/prediction and error statistics
… +90 lines

Status: the reference model is done and validated. I'm generating the test vectors and the exp ROM from your trained checkpoint now.

  Ran 1 shell command

Five real MNIST cases are generated and all classified correctly, with the hardware model within 1 LSB of float64; I'm committing them in two small commits next. · summary

  Ran 1 shell command

Test data is committed; next I'm writing the RTL, starting with the memory and the matrix-multiply engine, built around 16-lane words and one dot-product pipeline for every product. · summary

● Write(rtl/attn/attn_defs.vh)
Wrote 36 lines to rtl/attn/attn_defs.vh
// attn_defs.vh -- memory map of the attention accelerator.
//
// The accelerator memory is an array of 256-bit words; one word holds 16 signed 16-bit
// elements (lane 0 = bits [15:0]).  A matrix row of C columns occupies C/16 consecutive
// words, so a matrix is simply a row-major int16 array that starts on a word boundary.
// To the CPU the whole memory therefore looks like a flat int16 array:
//     byte address of element e (of the whole memory) = 2 * e,   e = 16 * word + lane
//
// Word addresses (must match model/attn_ref.py usage, fw/acc_map.h and scripts/check_map.py):
//     name   word   shape (rows x words/row)   contents
… +26 lines

● Write(rtl/attn/ram_sdp.v)
Wrote 26 lines to rtl/attn/ram_sdp.v
// ram_sdp -- simple dual-port RAM: one write port, one read port, synchronous read.
// Written in the plain inference style so Quartus maps it onto M9K block RAM.
// "no_rw_check": the design never reads and writes the same address in the same cycle,
// so Quartus does not need to add read-during-write bypass logic.
module ram_sdp #(
    parameter WIDTH = 16,
    parameter DEPTH = 1104,
    parameter AW    = 11
) (
    input  wire             clk,
… +16 lines

● Write(rtl/attn/attn_mem.v)
Wrote 29 lines to rtl/attn/attn_mem.v
// attn_mem -- accelerator memory: NWORDS words of 16 lanes x 16 bit, one write port and two
// independent read ports (A and B, 1-cycle latency).  Every lane is its own 16-bit RAM so
// single elements can be written; the second read port is a duplicate copy of the whole
// memory that receives the same writes (the usual way to get 2R1W out of block RAM).
`include "attn_defs.vh"

module attn_mem (
    input  wire                clk,
    input  wire                we,
    input  wire [15:0]         we_lane,    // per-lane write enable (with we)
… +19 lines

● Write(rtl/attn/mm_dot16.v)
Wrote 58 lines to rtl/attn/mm_dot16.v
// mm_dot16 -- pipelined 16-lane signed dot product that accumulates across several chunks.
//
// Every cycle a 16-element chunk of A and of B is presented (256 bits each).  A dot product
// of length K = 16*n takes n consecutive chunks; `first` marks its first chunk, `last` its
// last.  The result appears on out_acc with out_vld = 1 for one cycle.
//
//   t0  a, b, vld, first, last presented
//   t1  16 products (16x16 -> 32 bit, embedded multipliers)
//   t2  4 partial sums of 4 products
//   t3  one 16-term sum
… +48 lines

● Write(rtl/attn/mm_engine.v)
Wrote 121 lines to rtl/attn/mm_engine.v
// mm_engine -- matrix-multiply engine:  C = sat16( round( A . B^T  >> shift ) )
//
//   A is  rows x K,   B is  cols x K,   C is  rows x cols     K = 16 << ksh
//   C[i][j] = sum_k A[i][k] * B[j][k]
//
// Both operands are stored row-major with the reduction index k contiguous, so one memory
// word (16 elements) from A and one from B feed the 16 multipliers every cycle.  A row of A
// or B occupies 2^ksh words, a row of C occupies 2^csh words (C row length = 16 << csh).
// Loops: i (rows of A), j (rows of B), kc (word within the row).  Results come out of the
// dot-product pipeline in issue order and are written back one element at a time.
… +111 lines

I'm writing the randomized test-vector generator next, covering the exp table, divider, matmul, softmax and full-accelerator cases against the reference model. · summary

● Write(model/gen_unit_vectors.py)
Wrote 213 lines to model/gen_unit_vectors.py
"""
Generate the randomized unit / system test vectors for the testbenches (numpy only).

    python model/gen_unit_vectors.py --out build/vec

    exp_all.hex        65536 lines: expected exp unit output for every possible input d
    div.txt            "num den quo" per line (decimal): divider test pairs
    mm/                matrix-multiply engine cases:  params.txt + case<n>_in.hex / case<n>_out.hex
    smx/               softmax unit cases:            params.txt + case<n>_in.hex / case<n>_out.hex
    sys/case<n>/       whole-accelerator cases:       wq wk wv x golden (random weights and inputs)
… +204 lines

I left a dead loop and an awkward tuple assignment in that file. Cleaning those up before moving on.

● Update(model/gen_unit_vectors.py)
Added 4 lines, removed 10 lines
    free = NWORDS - sum(sizes)
    if free < 0:
        return None
    cuts = sorted(rng.integers(0, free + 1, len(sizes)))
    offs, pos = [], 0
    for size, cut in zip(sizes, cuts):
        offs.append(pos + cut - (cuts[0] if False else 0) if False else 0)
    # simple, robust variant: shuffle the order and give each region a random gap
    order = rng.permutation(len(sizes))
    gaps = rng.multinomial(free, np.ones(len(sizes) + 1) / (len(sizes) + 1))
    offs = [0] * len(sizes)
    pos = 0
    order = rng.permutation(len(sizes))                      # random order in memory
    gaps = rng.multinomial(free, [1.0 / (len(sizes) + 1)] * (len(sizes) + 1))
    offs, pos = [0] * len(sizes), 0
    for n, idx in enumerate(order):
        pos += gaps[n]
        pos += int(gaps[n])
        offs[idx] = pos
        pos += sizes[idx]
    return offs

● Update(model/gen_unit_vectors.py)
Added 4 lines, removed 2 lines
                cols = min(cols, 16 << csh)
        p = (offs[0], offs[1], offs[2], rows, cols, ksh, csh, shift)
        mem = rand_block(rng, NWORDS * 16, "small")                     # background: unrelated data
        ka, kb = rng.choice(kinds[:4]) if n >= 4 else ("small" if n % 2 else "full"), \
                 rng.choice(kinds[:4]) if n >= 4 else ("small" if n % 2 else "full")
        if n >= 4:
            ka, kb = rng.choice(kinds[:4]), rng.choice(kinds[:4])
        else:
            ka = kb = "small" if n % 2 else "full"
        for base, count, kind in ((p[0], rows << ksh, ka), (p[1], cols << ksh, kb)):
            mem[base * 16: (base + count) * 16] = rand_block(rng, count * 16, kind)
        write_hex(f"{out}/mm/case{n}_in.hex", mem)

● Write(tb/tb_mm.v)
Wrote 144 lines to tb/tb_mm.v
// tb_mm -- unit test of the matrix-multiply engine (mm_engine + mm_dot16 + attn_mem).
//
// Every case in vec/mm/params.txt is a full memory image before (case<n>_in.hex) and the
// image the reference model predicts afterwards (case<n>_out.hex).  The test loads the
// image, runs one engine job with random shape / shift, then compares the *whole* memory,
// so stray writes outside the result region are caught as well.  It also checks that the
// engine really streams one word pair per cycle (cycles ~ rows*cols*2^ksh).
`timescale 1ns/1ps
`include "attn_defs.vh"
… +134 lines

itoa would embed a NUL byte mid-string, which breaks file names. I'll switch to the standard $sformat idiom.

  Ran 1 shell command

I'm adding a runner script that compiles each testbench with iverilog from build/ and fails unless it prints a PASS line, then I'll generate vectors and run the engine test on the server. · summary

● Write(scripts/run_tb.sh)
Wrote 30 lines to scripts/run_tb.sh
#!/bin/bash
# run_tb.sh NAME TOP SRC...   -- compile one testbench with Icarus Verilog and run it.
#
#   NAME  short name used for the .vvp / .log files in build/
#   TOP   top-level module of the testbench
#   SRC   Verilog source files (testbench first, then RTL), paths relative to the repo root
#
# The simulation runs with build/ as the working directory, so every testbench refers to
# vectors as "vec/..." and to repo files as "../data/...", "../rtl/...".
# Exit status is 0 only if the log contains a "TB_RESULT <top> PASS" line and no FAIL line.
… +20 lines

  Ran 2 shell commands

❯ commit to a new branch without claude attribution along the way

I've confirmed the work sits on the new soc-backup branch, and the engine's first full run passed (20 cases, 353,280 checks, 0 errors). I'm committing the engine next. · summary

  Ran 1 shell command

Branch and attribution are clean, so I'm moving on to the softmax pieces: the exp unit, the divider, and the row-wise softmax, each with a testbench. The exp test will run exhaustively over all 65,536 inputs. · summary

● Write(rtl/attn/smx_exp.v)
Wrote 45 lines to rtl/attn/smx_exp.v
// smx_exp -- exp(-d) for the softmax.
//
//   d       distance below the row maximum, unsigned Q4.12 (0 .. 65535, i.e. 0 .. 16)
//   out_e   exp(-d/4096) as unsigned Q1.15 (0 .. 32768)
//
// Table lookup with linear interpolation (see model/attn_ref.py exp_q15):
//   u = d[15:7] (512 segments of width 1/32),  r = d[6:0]
//   e = T[u] - ((slope[u] * r + 64) >> 7)
// The ROM word is {T[u] (16 bit), slope[u] (11 bit)} with slope[u] = T[u] - T[u+1].
// Three pipeline stages (ROM read, multiply, subtract), one result per cycle.
… +35 lines

● Write(rtl/attn/smx_div.v)
Wrote 43 lines to rtl/attn/smx_div.v
// smx_div -- sequential restoring divider for the softmax normalisation.
//
//   quo = floor(num * 2^15 / den)        requires num <= den, so quo <= 2^15
//
// num is an exp value (unsigned Q1.15, <= 32768), den is the sum of the 16 exp values of the
// row (<= 16 * 32768 = 2^19).  The 16 quotient bits are the integer bit (num >= den) followed
// by 15 fractional bits, one per cycle, so a division takes 16 cycles; `done` pulses with
// the result valid in the cycle after the last iteration.
module smx_div (
    input  wire        clk,
… +33 lines

● Write(rtl/attn/smx_unit.v)
Wrote 117 lines to rtl/attn/smx_unit.v
// smx_unit -- row-wise softmax over 16-element rows stored one row per memory word.
//
// Scores S (signed Q4.12) are replaced in place by probabilities P (Q1.15), per row:
//   m = max(s);  d = m - s;  e = exp(-d);  P = min(e * 2^15 / sum(e), 32767)
//
// Everything is element-serial around a few shift registers, so the logic is tiny:
//   row   scores of the current row; rotates by one element per cycle
//   ebuf  exp values (filled as the exp pipeline delivers them), consumed by the divider
//   pbuf  finished probabilities, written back as one 256-bit word
// About 330 cycles per row.
… +107 lines

Status: the softmax RTL is written (exp unit, divider, row unit). I'm writing three testbenches for it now. The exp test covers all 65,536 inputs, plus a pass with random valid gaps.

● Write(tb/tb_exp.v)
Wrote 69 lines to tb/tb_exp.v
// tb_exp -- exhaustive test of the exp unit: all 65536 possible inputs d against the
// reference model (vec/exp_all.hex).  Run twice: streaming back to back, and with random
// gaps in the input valid, to check the pipeline's valid handling and ordering.
`timescale 1ns/1ps

module tb_exp;
    reg clk = 0;
    reg resetn = 0;
    always #10 clk = ~clk;
… +59 lines

● Write(tb/tb_div.v)
Wrote 49 lines to tb/tb_div.v
// tb_div -- test of the sequential divider against integer division from the model.
// vec/div.txt holds "num den quo" per line (decimal), quo = floor(num * 2^15 / den).
`timescale 1ns/1ps

module tb_div;
    reg clk = 0;
    reg resetn = 0;
    always #10 clk = ~clk;

    reg         start = 0;
… +40 lines

● Write(tb/tb_smx.v)
Wrote 110 lines to tb/tb_smx.v
// tb_smx -- unit test of the softmax unit (smx_unit + smx_exp + smx_div + attn_mem).
//
// Each case in vec/smx/params.txt ("base rows") is a full memory image with random score
// rows (wide, narrow, all equal, one-hot, ties, extremes ...) before and the image the
// reference model predicts after the in-place softmax; the whole memory is compared.
`timescale 1ns/1ps
`include "attn_defs.vh"

module tb_smx;
    parameter VEC = "vec/smx";
… +100 lines

  Ran 1 shell command

The exp unit is bit-exact for all 65,536 inputs, and the divider passes. The softmax unit has a syntax error that I need to look at.

  Read 1 file

dist is a SystemVerilog keyword (I compile with -g2005-sv). Renaming it.

  Ran 1 shell command

The softmax unit is bit-exact against the model on all cases, with the full 16-row softmax taking 5,248 cycles (328 per row, as designed). I'll tidy one unused variable and commit.

  Ran 1 shell command

Now the accelerator's control and bus pieces: the phase controller (six steps per run), the memory-mapped slave interface, and the top-level that arbitrates the memory ports.

● Write(rtl/attn/attn_ctrl.v)
Wrote 85 lines to rtl/attn/attn_ctrl.v
// attn_ctrl -- sequencer for one attention run (six steps, started by `start`).
//
//   step  unit      A      B      C      rows cols ksh csh shift
//   1     matmul    X      Wk     K       16   64   2   2   12     K = X Wk^T
//   2     matmul    Wv     X      V^T     64   16   2   0   12     V^T = Wv X^T   (V comes out transpo
sed)
//   3     matmul    Q      K      S       16   16   2   0   15     S = Q K^T / 8  (2^-3 folded into th
//   4     softmax   S (in place, 16 rows) -> P
//   5     matmul    P      V^T    O       16   64   0   2   15     O = P V
//
… +76 lines

● Write(rtl/attn/attn_bus.v)
Wrote 76 lines to rtl/attn/attn_bus.v
// attn_bus -- memory-mapped slave of the accelerator (PicoRV32 native bus handshake:
// `valid` is held until `ready`).  Byte offsets inside the accelerator region:
//
//   0x00000 - 0x0ffff   memory window: the accelerator memory as a flat int16 array
//                       (element e at byte 2*e, see attn_defs.vh); only 16-/32-bit
//                       accesses are supported.  Accesses are held off (ready stays low)
//                       while a run is in progress, so software never sees half-updated data.
//   0x10000  CTRL       write bit 0 = 1: start a run (ignored while busy)
//   0x10004  STATUS     bit 0 busy, bit 1 finished (sticky until the next start)
//   0x10008  CYCLES     clock cycles used by the last run
… +66 lines

● Write(rtl/attn/attn_accel.v)
Wrote 86 lines to rtl/attn/attn_accel.v
// attn_accel -- single-head attention accelerator:  O = softmax(Q K^T / sqrt(64)) V
//
//   Q = X Wq^T, K = X Wk^T, V = X Wv^T   X: 16 tokens x 64 features, W: 64 x 64   (Q4.12)
//
// A memory-mapped peripheral: software loads X and the weights into the memory window,
// writes CTRL.start, waits for STATUS.finished and reads O back (see attn_bus.v).
// Datapath: one 16-lane matrix engine (mm_engine) does all five matrix products and a
// small serial unit (smx_unit) does the softmax; attn_ctrl sequences them.  The memory
// ports belong to the CPU while idle and to the active compute unit while busy.
`include "attn_defs.vh"
… +76 lines

I'm writing a system-level testbench that drives the accelerator only through its bus, checking loaded weights, status polling, and output against golden data, including a mid-run read that must stall. It will also write an output file and a VCD. · summary

● Write(tb/tb_attn.v)
Wrote 252 lines to tb/tb_attn.v
// tb_attn -- system test of the whole attention accelerator through its bus interface, driven
// exactly like the CPU will drive it (load W and X, write CTRL, poll STATUS, read O back).
//
//   1. register / memory-window checks (ID, full-window write+read-back, 16-bit stores,
//      out-of-range accesses)
//   2. the real trained-model cases data/case0..4: O must equal golden.hex bit for bit and stay
//      within TOL_FLOAT LSB of the float64 attention (golden_float.hex); the outputs are
//      also written to out/case<n>_O.hex and case 0 is dumped to out/attn_case0.vcd
//   3. random cases vec/sys/case*: bit-exact against the model (random weights, saturating
//      and degenerate inputs)
… +245 lines

  Ran 1 shell command

The full accelerator passed its first system run, with all 16,926 checks clean. I'm silencing the harmless $readmemh warnings and running Verilator lint before I commit. · summary

  Ran 1 shell command

Lint turned up no real bugs, only implicit width extensions and a few provably unused bits. I'm making the sign extensions explicit and adding narrow, commented waivers where a bit is provably constant. · summary

  Ran 1 shell command

Lint passes cleanly under -Wall, and since the RTL refactor means everything needs re-verifying, I'm writing a top-level Makefile so one make test runs all five testbenches. · summary

● Write(Makefile)
Wrote 54 lines to Makefile
# Attention accelerator -- build, test and FPGA flow
#
#   make test        all accelerator unit + system testbenches (Icarus Verilog)
#   make lint        Verilator -Wall lint of the RTL
#   make vectors     regenerate the randomized test vectors in build/vec (numpy)
#   make help        list the other targets (SoC, firmware, FPGA)
#
# Tools (override on the command line if they are not in PATH):
#   PYTHON=python3  IVERILOG=iverilog  VVP=vvp  VERILATOR=verilator
#   RISCV_PREFIX=riscv32-unknown-elf-   QUARTUS_BIN=<quartus>/bin
… +44 lines

Status: the accelerator is functionally complete and lint-clean. I'm re-running the entire test suite on the server after the lint refactor to confirm nothing changed behaviour.

  Ran 1 shell command

All five testbenches pass from a clean state, and lint is clean. Committing the controller, bus interface and top-level, then the system testbench and Makefile.

  Ran 1 shell command

The accelerator is committed, so I'm synthesizing and fitting it alone in Quartus for the DE2-115's Cyclone IV E at 50 MHz to catch block RAM, multiplier, $readmemh path, and timing issues early. · summary
