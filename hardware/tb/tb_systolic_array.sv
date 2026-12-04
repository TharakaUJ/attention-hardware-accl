`timescale 1ns/1ps

module tb_systolic_array;

localparam int H = 4;
    localparam int W = 4;
    localparam int K = 4;

logic clk = 0;
    logic rst_n = 0;
    logic en = 0;
    logic clear = 0;

logic signed [7:0] act_in [0:H-1];
    logic signed [7:0] weight_in [0:W-1];

logic act_valid_in [0:H-1];
    logic weight_valid_in [0:W-1];

    logic signed [31:0] result [0:H*W-1];

logic signed [7:0] A [0:H-1][0:K-1];
    logic signed [7:0] B [0:K-1][0:W-1];

    integer expected [0:H-1][0:W-1];

    integer i, j, k, t;

    always #5 clk = ~clk;

systolic_array #(
        .DATA_WIDTH(8),
        .ARRAY_WIDTH(W),
        .ARRAY_HEIGHT(H)
    ) dut (.*);

    initial begin

// Initialize matrices
        for (i = 0; i<H; i++) begin
            for (k = 0; k<K; k++)
                A[i][k] = i + k + 1;
        end

        for (k = 0; k <K; k++) begin
            for (j = 0; j<W; j++)
                B[k][j] = (k + 1) * (j + 1) - 3;
        end

// Calculate reference GEMM result
        for (i = 0; i<H; i++) begin
            for (j = 0; j<W; j++) begin
                expected[i][j] = 0;

                for (k = 0; k <K; k++)
                    expected[i][j] += A[i][k] * B[k][j];
            end
        end

// Initialize inputs
        for (i = 0; i<H; i++) begin
            act_in[i] = 0;
            act_valid_in[i] = 0;
        end

        for (j = 0; j <W; j++) begin
            weight_in[j] = 0;
            weight_valid_in[j] = 0;
        end

// Reset
        #20;
        rst_n = 1;

// Clear accumulators
        @(negedge clk);
        clear = 1;
        en = 1;

@(negedge clk);
        clear = 0;

// Feed skewed operands
        for (t = 0; t< K+H+W-2; t++) begin

// Activation rows: row i delayed by i cycles
            for (i = 0; i<H; i++) begin
                act_in[i] = 0;
                act_valid_in[i] = 0;

                if (t >= i && t-i <K) begin
                    act_in[i] = A[i][t-i];
                    act_valid_in[i] = 1;
                end
            end

// Weight columns: column j delayed by j cycles
            for (j = 0; j<W; j++) begin
                weight_in[j] = 0;
                weight_valid_in[j] = 0;

                if (t >= j && t-j <K) begin
                    weight_in[j] = B[t-j][j];
                    weight_valid_in[j] = 1;
                end
            end

@(negedge clk);
        end

// Stop feeding operands
        for (i = 0; i<H; i++)
            act_valid_in[i] = 0;

        for (j = 0; j <W; j++)
            weight_valid_in[j] = 0;

// Allow pipeline to drain
        repeat (2) @(posedge clk);
        #1;

// Compare results
        for (i = 0; i<H; i++) begin
            for (j = 0; j< W; j++) begin

$display("C[%0d][%0d] = %0d, Expected = %0d",
                         i, j,
                         result[i*W+j],
                         expected[i][j]);

if (result[i*W+j] !== expected[i][j])
                    $fatal(1, "ARRAY FAILED at C[%0d][%0d]", i, j);

end
        end

$display("--------------------------------");
        $display("SYSTOLIC ARRAY TEST PASSED");
        $display("--------------------------------");

$finish;
    end

endmodule