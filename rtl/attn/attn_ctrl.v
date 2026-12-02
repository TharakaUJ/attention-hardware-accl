// attn_ctrl -- sequencer for one attention run (six steps, started by `start`).
//
//   step  unit      A      B      C      rows cols ksh csh shift
//   0     matmul    X      Wq     Q       16   64   2   2   12     Q = X Wq^T
//   1     matmul    X      Wk     K       16   64   2   2   12     K = X Wk^T
//   2     matmul    Wv     X      V^T     64   16   2   0   12     V^T = Wv X^T   (V comes out transposed)
//   3     matmul    Q      K      S       16   16   2   0   15     S = Q K^T / 8  (2^-3 folded into the shift)
//   4     softmax   S (in place, 16 rows) -> P
//   5     matmul    P      V^T    O       16   64   0   2   15     O = P V
//
// Each step starts the unit, waits for its `done`, then moves on.  `busy` covers the whole
// run, `finished` stays set until the next start and `cycles` holds the length of the
// last run.
`include "attn_defs.vh"

module attn_ctrl (
    input  wire               clk,
    input  wire               resetn,
    input  wire               start,
    output reg                busy,
    output reg                finished,
    output reg  [31:0]        cycles,
    // matrix engine job
    output reg                mm_start,
    output reg  [`ADDR_W-1:0] mm_a,
    output reg  [`ADDR_W-1:0] mm_b,
    output reg  [`ADDR_W-1:0] mm_c,
    output reg  [6:0]         mm_rows,
    output reg  [6:0]         mm_cols,
    output reg  [2:0]         mm_ksh,
    output reg  [2:0]         mm_csh,
    output reg  [4:0]         mm_shift,
    input  wire               mm_done,
    // softmax job (base = `W_S, 16 rows)
    output reg                smx_start,
    input  wire               smx_done,
    output wire               use_smx       // 1 while step 4 owns the memory ports
);
    localparam STEP_SMX = 3'd4, STEP_LAST = 3'd5;

    reg [2:0] step;
    reg       waiting;                       // current step has been started

    assign use_smx = (step == STEP_SMX);

    always @* begin
        mm_a = `W_X;  mm_b = `W_WQ; mm_c = `W_Q;
        mm_rows = 7'd16; mm_cols = 7'd64; mm_ksh = 3'd2; mm_csh = 3'd2; mm_shift = 5'd12;
        case (step)
            3'd1: begin mm_b = `W_WK; mm_c = `W_K; end
            3'd2: begin mm_a = `W_WV; mm_b = `W_X; mm_c = `W_VT;
                        mm_rows = 7'd64; mm_cols = 7'd16; mm_csh = 3'd0; end
            3'd3: begin mm_a = `W_Q; mm_b = `W_K; mm_c = `W_S;
                        mm_cols = 7'd16; mm_csh = 3'd0; mm_shift = 5'd15; end
            default: if (step == STEP_LAST) begin
                        mm_a = `W_S; mm_b = `W_VT; mm_c = `W_O;
                        mm_ksh = 3'd0; mm_shift = 5'd15; end
        endcase
    end

    always @(posedge clk) begin
        if (!resetn) begin
            busy <= 1'b0; finished <= 1'b0; cycles <= 32'd0; step <= 3'd0; waiting <= 1'b0;
            mm_start <= 1'b0; smx_start <= 1'b0;
        end else begin
            mm_start  <= 1'b0;
            smx_start <= 1'b0;
            if (!busy) begin
                if (start) begin
                    busy <= 1'b1; finished <= 1'b0; cycles <= 32'd0; step <= 3'd0; waiting <= 1'b0;
                end
            end else begin
                cycles <= cycles + 32'd1;
                if (!waiting) begin
                    if (use_smx) smx_start <= 1'b1; else mm_start <= 1'b1;
                    waiting <= 1'b1;
                end else if (use_smx ? smx_done : mm_done) begin
                    waiting <= 1'b0;
                    if (step == STEP_LAST) begin busy <= 1'b0; finished <= 1'b1; end
                    else step <= step + 3'd1;
                end
            end
        end
    end
endmodule
