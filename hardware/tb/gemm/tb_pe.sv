
`timescale 1ns/1ps

module tb_systolic_pe;

    logic clk = 0;
    logic rst_n = 0;
    logic en = 0;
    logic clear = 0;

    logic signed [7:0] act_in;
    logic signed [7:0] weight_in;

    logic act_valid_in;
    logic weight_valid_in;

    logic signed [7:0] act_out;
    logic signed [7:0] weight_out;

    logic act_valid_out;
    logic weight_valid_out;

    logic signed [31:0] psum_out;

    always #5 clk = ~clk;

    systolic_pe dut (.*);

    initial begin
        act_in = 0;
        weight_in = 0;
        act_valid_in = 0;
        weight_valid_in = 0;

        #20;
        rst_n = 1;

        @(negedge clk);
        clear = 1;
        en = 1;

        @(negedge clk);
        clear = 0;

        // First MAC: 2 * 3
        act_in = 2;
        weight_in = 3;
        act_valid_in = 1;
        weight_valid_in = 1;

        @(negedge clk);

        // Second MAC: 4 * 5
        act_in = 4;
        weight_in = 5;

        @(negedge clk);

        act_valid_in = 0;
        weight_valid_in = 0;

        @(posedge clk);
        #1;

        if (psum_out !== 32'sd26)
            $fatal(1, "PE FAILED: Expected 26, got %0d", psum_out);

        $display("PE TEST PASSED: psum = %0d", psum_out);

        $finish;
    end

endmodule
