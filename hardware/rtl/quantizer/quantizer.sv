`timescale 1ps/1ps

// Requantization unit: 16 signed 32-bit accumulators -> 16 signed int8.
//
// Golden model (software must match this bit for bit):
//   prod = signed64(acc) * signed64(multiplier)
//   r    = (shift == 0) ? prod : (prod + (1 <<< (shift-1))) >>> shift   // round half up, arithmetic shift
//   r    = r + signed(zero_point)
//   lo   = relu ? signed(zero_point) : -128
//   out  = clamp(r, lo, 127)                                            // signed int8
//
// Asserted input range: |acc| <= 2^31, |multiplier| <= 2^31, shift in 0..62.
// Under that range the 64-bit product plus the rounding term cannot overflow.
// shift = 63 is outside the range; the controller rejects it with an error.
// ReLU clamps at zero_point because zero_point is real 0 in the output domain.
//
// Interface contract (same handshake as gemm):
//   - start is a 1-cycle pulse; busy is high the cycle after start and low when done.
//     A start while busy is ignored.
//   - multiplier / shift / zero_point / relu / acc_in must be held stable until busy falls.
//   - q_out is valid from the moment busy falls and held until the next start's run
//     overwrites it. It is registered, so later changes on acc_in do not affect it.
//   - q_out packing matches an activation tile: row r is word r, element c in bits
//     [8c +: 8], so a quantized tile can be reloaded with LOAD_ACT unchanged.
//   - busy is high for ARRAY_SIZE*ARRAY_SIZE/LANES + 1 cycles.
//
// Datapath: LANES elements per cycle, two register stages (multiply, then
// round/shift/offset/clamp).
//
// Hooks for later versions (not implemented): per-column int32 bias add in front of
// the multiplier stage; per-channel multiplier/shift selected by the element column.
module quantizer #(
    parameter int ARRAY_SIZE = 4,
    parameter int LANES      = 4,
    parameter int NUM_ELEMS  = ARRAY_SIZE * ARRAY_SIZE,
    parameter int Q_WORDS    = NUM_ELEMS * 8 / 32,
    parameter int GROUPS     = NUM_ELEMS / LANES,
    parameter int CW         = $clog2(GROUPS + 1)
) (
    input  logic clk,
    input  logic rst_n,
    input  logic start,
    input  logic [31:0] multiplier,
    input  logic [5:0]  shift,
    input  logic [7:0]  zero_point,
    input  logic        relu,
    input  logic [NUM_ELEMS-1:0][31:0] acc_in,
    output logic        busy,
    output logic [Q_WORDS-1:0][31:0] q_out
);
    initial begin
        if ((NUM_ELEMS * 8) % 32 != 0)
            $fatal(1, "quantizer: NUM_ELEMS*8 must be a multiple of 32");
        if (LANES < 1 || NUM_ELEMS % LANES != 0)
            $fatal(1, "quantizer: LANES must be >= 1 and divide NUM_ELEMS");
    end

    function automatic logic [7:0] finish(input logic signed [63:0] prod,
                                          input logic [5:0] sh,
                                          input logic [7:0] zp,
                                          input logic rl);
        /* verilator lint_off UNUSEDSIGNAL */
        logic signed [63:0] rnd, r, zp64, lo, hi, c;   // only c[7:0] is returned
        /* verilator lint_on UNUSEDSIGNAL */
        zp64 = 64'($signed(zp));
        if (sh == 6'd0) rnd = prod;
        else            rnd = (prod + (64'sd1 <<< (sh - 6'd1))) >>> sh;
        r  = rnd + zp64;
        lo = rl ? zp64 : -64'sd128;
        hi = 64'sd127;
        c  = (r < lo) ? lo : ((r > hi) ? hi : r);
        return c[7:0];
    endfunction

    logic [CW-1:0] cnt;                         // next group to issue
    logic          valid0;                      // product registers hold a group
    logic [CW-1:0] idx0;                        // which group
    logic signed [LANES-1:0][63:0] prod_r;
    logic [NUM_ELEMS-1:0][7:0]     q_bytes;

    assign q_out = q_bytes;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy    <= 1'b0;
            cnt     <= '0;
            valid0  <= 1'b0;
            idx0    <= '0;
            prod_r  <= '0;
            q_bytes <= '0;
        end else begin
            valid0 <= 1'b0;
            if (!busy) begin
                if (start) begin
                    busy <= 1'b1;
                    cnt  <= '0;
                end
            end else begin
                // stage 0: multiply one group
                if (int'(cnt) < GROUPS) begin
                    for (int l = 0; l < LANES; l++)
                        prod_r[l] <= $signed(acc_in[int'(cnt) * LANES + l]) * $signed(multiplier);
                    idx0   <= cnt;
                    valid0 <= 1'b1;
                    cnt    <= cnt + CW'(1);
                end
                // stage 1: round, shift, offset, clamp
                if (valid0) begin
                    for (int l = 0; l < LANES; l++)
                        q_bytes[int'(idx0) * LANES + l] <= finish(prod_r[l], shift, zero_point, relu);
                    if (int'(idx0) == GROUPS - 1) busy <= 1'b0;
                end
            end
        end
    end
endmodule
