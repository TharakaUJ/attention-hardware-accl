`timescale 1ps/1ps

// Self-checking testbench for gemm (square N x N only).
//   * act_in and result_out are row-major; weight_in is pre-transposed
//     (column-major: weight_in[j*N+k] = B[k][j]), as the compiler would emit it
//   * result = act * weight, signed
//   * a one-cycle write_en pulse loads a tile buffer
//   * results are valid as soon as busy falls
module tb_gemm;
    localparam int DW      = 8;
    localparam int N       = 4;
    localparam int TIMEOUT = 20 * N * N;

    logic clk = 0;
    logic rst_n, en, start, busy;
    logic write_en_act    [0:N*N-1];
    logic write_en_weight [0:N*N-1];
    logic signed [DW-1:0] act_in    [0:N*N-1];
    logic signed [DW-1:0] weight_in [0:N*N-1];
    logic signed [31:0]   result_out [0:N*N-1];

    int A [0:N*N-1];
    int B [0:N*N-1];
    int errors = 0;

    gemm #(.DATA_WIDTH(DW), .ARRAY_HEIGHT(N), .ARRAY_WIDTH(N)) dut (.*);

    always #500 clk = ~clk;

    task automatic reset_dut();
        rst_n = 0; en = 1; start = 0;
        for (int i = 0; i < N*N; i++) begin
            write_en_act[i] = 0; write_en_weight[i] = 0;
            act_in[i] = '0;      weight_in[i] = '0;
        end
        repeat (3) @(negedge clk);
        rst_n = 1;
        @(negedge clk);
    endtask

    task automatic load();
        @(negedge clk);
        for (int i = 0; i < N*N; i++) begin
            act_in[i]    = A[i][DW-1:0];
            weight_in[(i % N) * N + i / N] = B[i][DW-1:0];
            write_en_act[i] = 1; write_en_weight[i] = 1;
        end
        @(negedge clk);
        for (int i = 0; i < N*N; i++) begin
            write_en_act[i] = 0; write_en_weight[i] = 0;
        end
    endtask

    task automatic run_case(string name, int stall_at = -1);
        int cycles, expected, bad;
        cycles = 0; bad = 0;
        load();

        start = 1;
        @(negedge clk);
        start = 0;
        if (busy !== 1'b1) begin
            $display("[%s] busy did not rise after start", name);
            errors++;
        end

        if (stall_at >= 0) begin
            repeat (stall_at) @(negedge clk);
            en = 0;
            repeat (5) @(negedge clk);
            en = 1;
        end

        while (busy !== 1'b0 && cycles < TIMEOUT) begin
            @(negedge clk);
            cycles++;
        end
        if (cycles >= TIMEOUT) $fatal(1, "[%s] timeout waiting for busy low", name);

        for (int r = 0; r < N; r++) begin
            for (int c = 0; c < N; c++) begin
                expected = 0;
                for (int k = 0; k < N; k++) expected += A[r*N+k] * B[k*N+c];
                if (result_out[r*N+c] !== expected) begin
                    $display("[%s] C[%0d][%0d] = %0d, expected %0d",
                             name, r, c, $signed(result_out[r*N+c]), expected);
                    bad++;
                end
            end
        end
        errors += bad;
        $display("[%s] %s (busy fell after %0d cycles)",
                 name, bad ? "FAIL" : "PASS", cycles);
    endtask

    function automatic int rand_s8();
        return int'($urandom_range(255)) - 128;
    endfunction

    task automatic randomize_ab();
        for (int i = 0; i < N*N; i++) begin
            A[i] = rand_s8(); B[i] = rand_s8();
        end
    endtask

    initial begin
        $dumpfile("tb_gemm.vcd");
        $dumpvars(0, tb_gemm);

        // identity * B: easiest case for spotting ordering or timing errors
        reset_dut();
        for (int i = 0; i < N*N; i++) begin
            A[i] = (i / N == i % N); B[i] = i + 1;
        end
        run_case("identity");

        reset_dut();
        for (int i = 0; i < N*N; i++) begin A[i] = 1; B[i] = 1; end
        run_case("ones");

        reset_dut();
        for (int i = 0; i < N*N; i++) begin A[i] = -128; B[i] = -128; end
        run_case("max_positive");

        reset_dut();
        for (int i = 0; i < N*N; i++) begin A[i] = -128; B[i] = 127; end
        run_case("max_negative");

        for (int t = 0; t < 20; t++) begin
            reset_dut();
            randomize_ab();
            run_case($sformatf("random_%0d", t));
        end

        // no reset in between: catches uncleared accumulators / stale flags
        reset_dut();
        for (int t = 0; t < 3; t++) begin
            randomize_ab();
            run_case($sformatf("back_to_back_%0d", t));
        end

        // freeze the design at every point of a run
        for (int s = 0; s <= 3*N; s++) begin
            randomize_ab();
            run_case($sformatf("en_stall_%0d", s), s);
        end

        if (errors == 0) $display("ALL TESTS PASSED");
        else             $display("FAILED with %0d errors", errors);
        $finish;
    end
endmodule