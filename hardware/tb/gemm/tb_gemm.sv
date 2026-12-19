`timescale 1ps/1ps

// Self-checking testbench for gemm (square N x N only).
//   * act_in, weight_in and result_out are all row-major; the DUT transposes the weights
//   * accumulate=1 at start adds onto the previous result, 0 clears first
//   * act_in / weight_in are bus-packed: BUS_WIDTH bits per word, element k of the
//     flattened tile sits in word k/ELEMS_PER_WORD at bits [(k%ELEMS_PER_WORD)*DW +: DW]
//     (element 0 in the LSBs)
//   * result = act * weight, signed
//   * a one-cycle write_en pulse per bus word loads a tile buffer
//   * results are valid as soon as busy falls
module tb_gemm #(parameter int N = 4);
    localparam int DW             = 8;
    localparam int BUS_WIDTH      = 32;
    localparam int TIMEOUT        = 20 * N * N;
    localparam int ELEMS_PER_WORD = BUS_WIDTH / DW;
    localparam int NUM_WORDS      = (N * N * DW) / BUS_WIDTH;

    // The tile buffers only support tiles that fill whole bus words
    initial begin
        if ((N * N * DW) % BUS_WIDTH != 0)
            $fatal(1, "N*N*DW must be a multiple of BUS_WIDTH");
    end

    logic clk = 0;
    logic rst_n, en, start, busy;
    logic accumulate;
    logic [NUM_WORDS-1:0] write_en_act;
    logic [NUM_WORDS-1:0] write_en_weight;
    logic [NUM_WORDS-1:0][BUS_WIDTH-1:0] act_in;
    logic [NUM_WORDS-1:0][BUS_WIDTH-1:0] weight_in;
    logic [N*N-1:0][BUS_WIDTH-1:0]       result_out;

    int A [0:N*N-1];
    int B [0:N*N-1];
    int C [0:N*N-1];   // reference result, carried across accumulating runs
    int errors = 0;

    gemm #(
        .DATA_WIDTH(DW),
        .BUS_WIDTH(BUS_WIDTH),
        .ARRAY_HEIGHT(N),
        .ARRAY_WIDTH(N)
    ) dut (.*);

    always #500 clk = ~clk;

    task automatic reset_dut();
        rst_n = 0; en = 1; start = 0; accumulate = 0;
        write_en_act = '0; write_en_weight = '0;
        for (int i = 0; i < N*N; i++) C[i] = 0;
        for (int w = 0; w < NUM_WORDS; w++) begin
            act_in[w] = '0; weight_in[w] = '0;
        end
        repeat (3) @(negedge clk);
        rst_n = 1;
        @(negedge clk);
    endtask

    logic [BUS_WIDTH-1:0] act_word, wgt_word;

    task automatic load();
        logic [DW-1:0] act_el [0:N*N-1];
        logic [DW-1:0] wt_el  [0:N*N-1];

        // Flatten: both row-major
        for (int i = 0; i < N*N; i++) begin
            act_el[i]                = A[i][DW-1:0];
            wt_el[i]                 = B[i][DW-1:0];
        end

        @(negedge clk);

        // Pack ELEMS_PER_WORD elements per bus word, element 0 in the LSBs
        for (int w = 0; w < NUM_WORDS; w++) begin
            for (int j = 0; j < ELEMS_PER_WORD; j++) begin
                act_word[j*DW +: DW] = act_el[w * ELEMS_PER_WORD + j];
                wgt_word[j*DW +: DW] = wt_el[w * ELEMS_PER_WORD + j];
            end
            act_in[w]    = act_word;   // one select at a time keeps Icarus happy
            weight_in[w] = wgt_word;
            write_en_act[w]    = 1;
            write_en_weight[w] = 1;
        end

        @(negedge clk);
        write_en_act = '0; write_en_weight = '0;
    endtask

    task automatic run_case(string name, int stall_at = -1, bit acc = 0);
        int cycles, expected, bad;
        cycles = 0; bad = 0;
        load();

        start = 1; accumulate = acc;
        @(negedge clk);
        start = 0; accumulate = !acc;   // must only be sampled with start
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
                expected = acc ? C[r*N+c] : 0;
                for (int k = 0; k < N; k++) expected += A[r*N+k] * B[k*N+c];
                C[r*N+c] = expected;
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
        $dumpfile("./build/tb_gemm.vcd");
        $dumpvars(0, tb_gemm);

        // identity * B: easiest case for spotting ordering or timing errors
        reset_dut();
        for (int i = 0; i < N*N; i++) begin
            A[i] = (i / N == i % N); B[i] = i % 100 + 1;   // stays in int8 for N = 16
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

        // accumulation, as used for K > N
        reset_dut();
        for (int t = 0; t < 8; t++) begin
            randomize_ab();
            run_case($sformatf("accumulate_%0d", t), -1, t != 0);
        end
        randomize_ab();
        run_case("clear_after_accumulate");
        for (int s = 0; s <= 3*N; s++) begin
            randomize_ab();
            run_case($sformatf("accumulate_stall_%0d", s), s, 1);
        end

        if (errors == 0) $display("ALL TESTS PASSED");
        else             $fatal(1, "FAILED with %0d errors", errors);
        $finish;
    end
endmodule