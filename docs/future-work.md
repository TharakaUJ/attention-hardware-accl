# Future work

Nothing on this page is implemented yet.

## Where the time goes now

One attention takes about 56,000 cycles ([`board_demo.txt`](../reports/board_demo.txt), last case):

| Part | Cycles | Share |
|---|---|---|
| CPU packs X into tiles | 28,414 | 51 % |
| CPU unpacks O | 8,479 | 15 % |
| Accelerator busy | 18,897 | 34 % |
| Starting programs and waiting | 278 | under 1 % |

So the CPU side is the largest target. With no change there, even an infinitely fast accelerator
would only make the attention about 1.5 times faster.

Inside the accelerator, loading data takes longer than multiplying. The Q program needs 16 GEMMs of
49 cycles, about 800 cycles, but it loads 32 tiles of 64 words, at least 2,048 cycles on the 32-bit
bus.

## Faster CPU side

- **Use a Nios V/g.** The Nios V/m has no multiply instruction. The V/g does, which would also help
  the float layers that make a digit take about 7.6 s.
- **Pack in hardware.** Let the accelerator read and write ordinary row-major matrices, so the CPU
  does not have to rearrange them.

## Buffers in block RAM

Move the tile, result and instruction buffers, and the AXI master's write registers, out of
flip-flops.

- **Gain:** fewer logic elements, and room for the changes below. The GEMM unit uses 30,374 logic
  cells, of which the array itself is 12,184.
- **To solve:** a block RAM gives one or two words per cycle, not a whole tile. The array would have
  to be fed slice by slice, and results read out row by row.

## Double buffering for the systolic array

Give each tile buffer two halves, so the next tile loads while the current one is multiplied.

- **Gain:** hides the multiply time behind the loads.
- **To solve:** loading is the slower half, so this alone leaves the bus as the limit. It works best
  together with a wider bus or fewer repeated loads: Q loads each of its 4 input tiles 4 times.

## A weight-stationary array with streaming

Keep the weights in the PEs and stream activations through without stopping, so the array does not
fill and drain for every tile.

- **Gain:** the array can take new input every cycle, and a loaded weight tile is reused for every
  row streamed through it.
- **To solve:** partial sums move through the array, so they need their own accumulator memory. With
  only 16 tokens, each weight tile is used for 16 rows per input, so the gain grows with longer
  sequences or batches.

## Better scheduling and arbitration

Let loads, GEMM, quantizer, softmax and stores run at the same time when they do not depend on each
other. Today the controller waits for each instruction to finish.

- **Gain:** for example, storing one result tile while the next one is computed.
- **To solve:** the controller must track which buffers are in use, and the units need arbitration
  for the single AXI master. It depends on double buffering, so there is a free buffer to work on.

## A possible order

1. Faster CPU side: the largest share of the time.
2. Block RAM buffers: frees the logic the rest needs.
3. Double buffering, together with overlapping instructions.
4. Weight-stationary streaming: the largest redesign, and easier once the memory path is faster.

Timing needs watching throughout: Fmax is 51.79 MHz for a 50 MHz clock.
