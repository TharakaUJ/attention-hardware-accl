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
//   t4  accumulator; out_vld = 1 when it holds a finished dot product
module mm_dot16 (
    input  wire              clk,
    input  wire              resetn,
    input  wire [255:0]      a,
    input  wire [255:0]      b,
    input  wire              vld,
    input  wire              first,
    input  wire              last,
    output reg               out_vld,
    output reg signed [39:0] out_acc
);
    reg signed [31:0] prod [0:15];
    reg signed [33:0] part [0:3];
    reg signed [35:0] sum;
    reg v1, v2, v3;
    reg f1, f2, f3;
    reg l1, l2, l3;

    genvar g;
    generate
        for (g = 0; g < 16; g = g + 1) begin : mul
            wire signed [15:0] ai = a[16*g +: 16];
            wire signed [15:0] bi = b[16*g +: 16];
            always @(posedge clk) prod[g] <= ai * bi;
        end
        for (g = 0; g < 4; g = g + 1) begin : add4
            wire signed [33:0] x0 = {{2{prod[4*g  ][31]}}, prod[4*g  ]};
            wire signed [33:0] x1 = {{2{prod[4*g+1][31]}}, prod[4*g+1]};
            wire signed [33:0] x2 = {{2{prod[4*g+2][31]}}, prod[4*g+2]};
            wire signed [33:0] x3 = {{2{prod[4*g+3][31]}}, prod[4*g+3]};
            always @(posedge clk) part[g] <= x0 + x1 + x2 + x3;
        end
    endgenerate

    wire signed [35:0] y0 = {{2{part[0][33]}}, part[0]};
    wire signed [35:0] y1 = {{2{part[1][33]}}, part[1]};
    wire signed [35:0] y2 = {{2{part[2][33]}}, part[2]};
    wire signed [35:0] y3 = {{2{part[3][33]}}, part[3]};
    wire signed [39:0] sum_x = {{4{sum[35]}}, sum};

    always @(posedge clk) begin
        sum <= y0 + y1 + y2 + y3;
        if (v3) out_acc <= f3 ? sum_x : out_acc + sum_x;
        f1 <= first; f2 <= f1; f3 <= f2;
        l1 <= last;  l2 <= l1; l3 <= l2;
    end

    always @(posedge clk) begin
        if (!resetn) begin
            v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; out_vld <= 1'b0;
        end else begin
            v1 <= vld; v2 <= v1; v3 <= v2;
            out_vld <= v3 & l3;
        end
    end
endmodule
