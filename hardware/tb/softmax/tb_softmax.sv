`timescale 1ps/1ps

// Self-checking bench for the softmax unit against softmax_fixed() in model/attn_int8.py.
// Vectors: python3 model/gen_softmax.py -> tb/vectors/softmax/tests.hex
//   number of tests, then per test: multiplier, shift, 64 S words, 16 expected P words
module tb_softmax;
    localparam int IN = 64, OUT = 16, PER_TEST = 2 + IN + OUT, MAX_TESTS = 100;
    localparam int CYCLES = 4 * (7 * 16 + 31);       // documented run time

    logic clk = 0, rst_n = 0, start = 0, busy;
    logic [IN-1:0]         write_en = '0;
    logic [IN-1:0][31:0]   data_in = '0;
    logic [31:0] multiplier = 0;
    logic [5:0]  shift = 0;
    logic [OUT-1:0][31:0]  p_out;

    always #5 clk = ~clk;

    softmax dut (.*);

    logic [31:0] vec [1 + MAX_TESTS * PER_TEST];
    int errors = 0;

    int base, cycles;                                // per test: first vector word, busy cycles

    initial begin
        $readmemh("tb/vectors/softmax/tests.hex", vec);
        repeat (3) @(posedge clk);
        rst_n = 1;

        for (int t = 0; t < int'(vec[0]); t++) begin
            base   = 1 + t * PER_TEST;
            cycles = 0;

            // fill the input buffer (one cycle, all words), set the parameters
            @(negedge clk);
            for (int i = 0; i < IN; i++) data_in[i] = vec[base + 2 + i];
            write_en   = '1;
            multiplier = vec[base];
            shift      = 6'(vec[base + 1]);
            @(negedge clk);
            write_en = '0;
            data_in  = '0;                           // the buffer must hold the data

            start = 1;
            @(negedge clk);
            start = 0;
            if (!busy) begin errors++; $display("FAIL test %0d: busy not high after start", t); end
            while (busy) begin cycles++; @(negedge clk); end
            if (cycles != CYCLES) begin
                errors++;
                $display("FAIL test %0d: busy for %0d cycles, expected %0d", t, cycles, CYCLES);
            end

            for (int i = 0; i < OUT; i++)
                if (p_out[i] !== vec[base + 2 + IN + i]) begin
                    errors++;
                    if (errors < 10)
                        $display("FAIL test %0d word %0d: got %h, expected %h",
                                 t, i, p_out[i], vec[base + 2 + IN + i]);
                end
        end

        if (errors == 0) $display("PASS: %0d tests, %0d cycles each", vec[0], CYCLES);
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end
endmodule
