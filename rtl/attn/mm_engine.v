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
//
// The job parameters are sampled when `start` is seen while idle.  `done` pulses once,
// the cycle after the last element has been written (busy is then already low).
`include "attn_defs.vh"

module mm_engine (
    input  wire               clk,
    input  wire               resetn,
    input  wire               start,
    input  wire [`ADDR_W-1:0] base_a,
    input  wire [`ADDR_W-1:0] base_b,
    input  wire [`ADDR_W-1:0] base_c,
    input  wire [6:0]         rows,     // 1..64
    input  wire [6:0]         cols,     // 1..64
    input  wire [2:0]         ksh,      // 0..3
    input  wire [2:0]         csh,      // 0..3, cols <= 16 << csh
    input  wire [4:0]         shift,    // 1..31
    output reg                busy,
    output reg                done,
    // operand read ports (1-cycle synchronous read)
    output wire [`ADDR_W-1:0] a_addr,
    output wire [`ADDR_W-1:0] b_addr,
    input  wire [255:0]       a_data,
    input  wire [255:0]       b_data,
    // element write port
    output reg                wr_en,
    output reg  [`ADDR_W-1:0] wr_addr,
    output reg  [3:0]         wr_lane,
    output reg  signed [15:0] wr_data
);
    // ---- latched job -------------------------------------------------------------------
    reg [`ADDR_W-1:0] r_a, r_b, r_c;
    reg [6:0]         r_rows, r_cols;
    reg [2:0]         r_ksh, r_csh;
    reg [4:0]         r_shift;

    // ---- issue side: walk i, j, kc and read one word of A and B per cycle --------------
    reg        run;
    reg [6:0]  i, j;
    reg [2:0]  kc;
    wire [2:0] kmax = (3'd1 << r_ksh) - 3'd1;

    assign a_addr = r_a + ({4'd0, i} << r_ksh) + {8'd0, kc};
    assign b_addr = r_b + ({4'd0, j} << r_ksh) + {8'd0, kc};

    // tags travel with the data: the memory adds one cycle of latency
    reg d_vld, d_first, d_last;
    always @(posedge clk) begin
        d_vld   <= run & resetn;
        d_first <= (kc == 3'd0);
        d_last  <= (kc == kmax);
    end

    // ---- dot-product pipeline ----------------------------------------------------------
    wire               o_vld;
    wire signed [39:0] o_acc;
    mm_dot16 dot (
        .clk(clk), .resetn(resetn), .a(a_data), .b(b_data),
        .vld(d_vld), .first(d_first), .last(d_last), .out_vld(o_vld), .out_acc(o_acc));

    // ---- output stage: round to nearest (half up), shift, saturate to int16 -------------
    wire signed [39:0] rnd = o_acc + (40'sd1 <<< (r_shift - 5'd1));
    wire signed [39:0] shf = rnd >>> r_shift;
    wire signed [15:0] sat = (shf >  40'sd32767)  ? 16'sh7fff :
                             (shf < -40'sd32768)  ? 16'sh8000 : shf[15:0];

    // ---- write-back side: results arrive in order, so count them separately ------------
    reg [6:0] io, jo;
    reg       wr_last;
    wire      o_final = (io == r_rows - 7'd1) && (jo == r_cols - 7'd1);

    always @(posedge clk) begin
        if (!resetn) begin
            busy <= 1'b0; done <= 1'b0; run <= 1'b0; wr_en <= 1'b0; wr_last <= 1'b0;
        end else begin
            done  <= 1'b0;
            wr_en <= 1'b0;
            wr_last <= 1'b0;

            if (start && !busy) begin
                r_a <= base_a; r_b <= base_b; r_c <= base_c;
                r_rows <= rows; r_cols <= cols; r_ksh <= ksh; r_csh <= csh; r_shift <= shift;
                busy <= 1'b1; run <= 1'b1;
                i <= 7'd0; j <= 7'd0; kc <= 3'd0; io <= 7'd0; jo <= 7'd0;
            end

            if (run) begin
                if (kc == kmax) begin
                    kc <= 3'd0;
                    if (j == r_cols - 7'd1) begin
                        j <= 7'd0;
                        if (i == r_rows - 7'd1) run <= 1'b0;
                        else                    i <= i + 7'd1;
                    end else j <= j + 7'd1;
                end else kc <= kc + 3'd1;
            end

            if (o_vld) begin
                wr_en   <= 1'b1;
                wr_addr <= r_c + ({4'd0, io} << r_csh) + {7'd0, jo[6:4]};
                wr_lane <= jo[3:0];
                wr_data <= sat;
                wr_last <= o_final;
                if (jo == r_cols - 7'd1) begin jo <= 7'd0; io <= io + 7'd1; end
                else                     jo <= jo + 7'd1;
            end

            if (wr_last) begin busy <= 1'b0; done <= 1'b1; end
        end
    end
endmodule
