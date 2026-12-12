`timescale 1ps/1ps
module tb_unified_memory_interface;
    localparam int A = 4, W = 4, I = 16, R = 16, N = A + W + I;

    logic [31:0] write_bus [0:N-1];
    logic        write_en  [0:N-1];
    logic [31:0] read_bus  [0:R-1];
    logic        write_en_act [0:A-1], write_en_weight [0:W-1], write_en_inst [0:I-1];
    logic signed [31:0] act_in [0:A-1], weight_in [0:W-1], result_out [0:R-1];
    logic [31:0] inst_in [0:I-1];
    int errors = 0;

    // testbench-only clock to pace stimulus and checks
    logic clk = 0;
    always #5 clk = ~clk;

    // inputs are registered, the same way the AXI slave drives them
    logic [31:0] next_bus [0:N-1], next_res [0:R-1];
    logic        next_en  [0:N-1];
    always_ff @(posedge clk) begin
        for (int i = 0; i < N; i++) begin
            write_bus[i] <= next_bus[i];
            write_en[i]  <= next_en[i];
        end
        for (int i = 0; i < R; i++) result_out[i] <= next_res[i];
    end

    unified_memory_interface dut (.*);

    task automatic check(string name, int idx, logic [31:0] got, logic [31:0] exp);
        if (got !== exp) begin
            errors++;
            $display("FAIL %s[%0d]: got %h, expected %h", name, idx, got, exp);
        end
    endtask

    task automatic check_all();
        @(posedge clk);
        @(negedge clk);
        for (int i = 0; i < A; i++) begin
            check("act_in", i, act_in[i], write_bus[i]);
            check("write_en_act", i, write_en_act[i], write_en[i]);
        end
        for (int i = 0; i < W; i++) begin
            check("weight_in", i, weight_in[i], write_bus[A+i]);
            check("write_en_weight", i, write_en_weight[i], write_en[A+i]);
        end
        for (int i = 0; i < I; i++) begin
            check("inst_in", i, inst_in[i], write_bus[A+W+i]);
            check("write_en_inst", i, write_en_inst[i], write_en[A+W+i]);
        end
        for (int i = 0; i < R; i++) check("read_bus", i, read_bus[i], result_out[i]);
    endtask

    initial begin
        // walking one-hot enable catches swapped or shifted indices
        for (int k = 0; k < N; k++) begin
            @(negedge clk);
            for (int i = 0; i < N; i++) begin
                next_en[i]  = (i == k);
                next_bus[i] = $urandom;
            end
            for (int i = 0; i < R; i++) next_res[i] = $urandom;
            check_all();
        end
        if (errors == 0) $display("PASS");
        else $fatal(1, "%0d errors", errors);
        $finish;
    end
endmodule