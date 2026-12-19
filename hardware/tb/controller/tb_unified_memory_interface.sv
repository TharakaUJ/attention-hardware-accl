`timescale 1ps/1ps
module tb_unified_memory_interface;
    localparam int A = 4, W = 4, I = 16, R = 16, Q = 4, SI = 64, SO = 16;
    localparam int N = A + W + I + SI;

    logic [N-1:0][31:0] write_bus;
    logic [N-1:0] write_en;
    logic [R+Q+SO-1:0][31:0] read_bus;
    logic [A-1:0] write_en_act;
    logic [W-1:0] write_en_weight;
    logic [I-1:0] write_en_inst;
    logic [A-1:0][31:0] act_in;
    logic [W-1:0][31:0] weight_in;
    logic [R-1:0][31:0] result_out;
    logic [Q-1:0][31:0] quant_out;
    logic [I-1:0][31:0] inst_in;
    logic [SI-1:0] write_en_sm;
    logic [SI-1:0][31:0] sm_in;
    logic [SO-1:0][31:0] sm_out;
    int errors = 0;

    // testbench-only clock to pace stimulus and checks
    logic clk = 0;
    always #5 clk = ~clk;

    // inputs are registered, the same way the AXI slave drives them
    logic [N-1:0][31:0] next_bus;
    logic [R-1:0][31:0] next_res;
    logic [Q-1:0][31:0] next_q;
    logic [SO-1:0][31:0] next_sm;
    logic [N-1:0] next_en;
    always_ff @(posedge clk) begin
        for (int i = 0; i < N; i++) begin
            write_bus[i] <= next_bus[i];
            write_en[i]  <= next_en[i];
        end
        for (int i = 0; i < R; i++) result_out[i] <= next_res[i];
        for (int i = 0; i < Q; i++) quant_out[i]  <= next_q[i];
        for (int i = 0; i < SO; i++) sm_out[i]    <= next_sm[i];
    end

    unified_memory_interface #(.INST_BUFFER_SIZE(I), .SM_IN_SIZE(SI), .SM_OUT_SIZE(SO)) dut (.*);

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
        for (int i = 0; i < Q; i++) check("read_bus_q", i, read_bus[R+i], quant_out[i]);
        for (int i = 0; i < SI; i++) begin
            check("sm_in", i, sm_in[i], write_bus[A+W+I+i]);
            check("write_en_sm", i, write_en_sm[i], write_en[A+W+I+i]);
        end
        for (int i = 0; i < SO; i++) check("read_bus_sm", i, read_bus[R+Q+i], sm_out[i]);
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
            for (int i = 0; i < Q; i++) next_q[i] = $urandom;
            for (int i = 0; i < SO; i++) next_sm[i] = $urandom;
            check_all();
        end
        if (errors == 0) $display("PASS");
        else $fatal(1, "%0d errors", errors);
        $finish;
    end
endmodule