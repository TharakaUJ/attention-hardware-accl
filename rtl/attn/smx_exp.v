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
module smx_exp #(
    parameter ROM_FILE = "../rtl/attn/exp_rom.hex"
) (
    input  wire        clk,
    input  wire        resetn,
    input  wire        in_vld,
    input  wire [15:0] in_d,
    output reg         out_vld,
    output reg  [15:0] out_e
);
    (* ramstyle = "M9K" *) reg [26:0] rom [0:511];
    initial $readmemh(ROM_FILE, rom);

    reg [26:0] word;      // stage 1: {T, slope}
    reg [6:0]  rem1;
    reg [17:0] prod;      // stage 2: slope * r + rounding constant
    reg [15:0] t2;
    reg        v1, v2;

    always @(posedge clk) begin
        word  <= rom[in_d[15:7]];
        rem1  <= in_d[6:0];
        prod  <= word[10:0] * rem1 + 18'd64;
        t2    <= word[26:11];
        out_e <= t2 - prod[17:7];
    end

    always @(posedge clk) begin
        if (!resetn) begin
            v1 <= 1'b0; v2 <= 1'b0; out_vld <= 1'b0;
        end else begin
            v1 <= in_vld; v2 <= v1; out_vld <= v2;
        end
    end
endmodule
