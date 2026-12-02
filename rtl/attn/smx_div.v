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
    input  wire        resetn,
    input  wire        start,      // ignored while a division is running
    input  wire [15:0] num,
    input  wire [19:0] den,
    output reg         done,
    output reg  [15:0] quo
);
    reg         run;
    reg  [4:0]  n;
    reg  [15:0] num_r;
    reg  [19:0] den_r;
    reg  [19:0] rem;

    // first step compares the number itself, later steps compare the shifted remainder
    wire [20:0] t  = (n == 5'd0) ? {5'd0, num_r} : {rem, 1'b0};
    wire        ge = (t >= {1'b0, den_r});
    // the new remainder is < den <= 2^19, so bit 20 of the 21-bit difference is always 0
    /* verilator lint_off UNUSED */
    wire [20:0] nxt = ge ? t - {1'b0, den_r} : t;
    /* verilator lint_on UNUSED */

    always @(posedge clk) begin
        if (!resetn) begin
            run <= 1'b0; done <= 1'b0;
        end else begin
            done <= 1'b0;
            if (start && !run) begin
                run <= 1'b1; n <= 5'd0; num_r <= num; den_r <= den;
            end else if (run) begin
                rem <= nxt[19:0];
                quo <= {quo[14:0], ge};
                n   <= n + 5'd1;
                if (n == 5'd15) begin run <= 1'b0; done <= 1'b1; end
            end
        end
    end
endmodule
