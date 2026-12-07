`timescale 1ns/1ps

module tb_results_buffer;

localparam int DATA_WIDTH = 8;
    localparam int HEIGHT = 16;
    localparam int WIDTH = 16;
    localparam int TOTAL = HEIGHT * WIDTH;

logic clk;
    logic rst_n;
    logic en;

logic [DATA_WIDTH-1:0] data_in [0:TOTAL-1];
    logic [DATA_WIDTH-1:0] data_out [0:TOTAL-1];

// --------------------------------------------
    // DUT
    // --------------------------------------------

results_buffer #(
        .DATA_WIDTH(DATA_WIDTH),
        .BUFFER_HEIGHT(HEIGHT),
        .BUFFER_WIDTH(WIDTH)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .data_in(data_in),
        .data_out(data_out)
    );

// --------------------------------------------
    // Clock
    // --------------------------------------------

initial clk = 0;
    always #5 clk = ~clk;

// --------------------------------------------
    // Test data generator
    // --------------------------------------------

function automatic logic [DATA_WIDTH-1:0] test_value(
        input int index,
        input int pattern
    );
        test_value = (index * 7 + pattern * 31 + 13) % 256;
    endfunction

// --------------------------------------------
    // Check all output elements
    // --------------------------------------------

    task automatic check_outputs(input int pattern);

begin
            for (int i = 0; i< TOTAL; i++) begin

if (data_out[i] !== test_value(i, pattern)) begin
                    $error(
                        "Mismatch at index %0d: got %0d expected %0d",
                        i,
                        data_out[i],
                        test_value(i, pattern)
                    );
                    $fatal;
                end

end
        end

    endtask

// --------------------------------------------
    // Main test
    // --------------------------------------------

    initial begin

rst_n = 1;
        en = 0;

        for (int i = 0; i <TOTAL; i++) begin
            data_in[i] = 0;
        end

// ----------------------------------------
        // 1. Asynchronous reset
        // ----------------------------------------

        $display("\n[TEST 1] Asynchronous reset");

#2;
        rst_n = 0;

        #1;

        for (int i = 0; i <TOTAL; i++) begin
            if (data_out[i] !== 0)
                $fatal(1, "Reset failed at index %0d", i);
        end

        $display("Reset passed.");

@(negedge clk);
        rst_n = 1;

// ----------------------------------------
        // 2. Capture first matrix
        // ----------------------------------------

        $display("\n[TEST 2] Capture matrix");

        @(negedge clk);

        for (int i = 0; i <TOTAL; i++) begin
            data_in[i] = test_value(i, 1);
        end

        en = 1;

@(posedge clk);
        #1;

        check_outputs(1);

        $display("Matrix capture passed.");

// ----------------------------------------
        // 3. Test enable hold
        // ----------------------------------------

        $display("\n[TEST 3] Enable hold");

        @(negedge clk);

        en = 0;

// Change input while disabled
        for (int i = 0; i<TOTAL; i++) begin
            data_in[i] = test_value(i, 2);
        end

@(posedge clk);
        #1;

// Output should still contain pattern 1
        check_outputs(1);

        $display("Enable hold passed.");

// ----------------------------------------
        // 4. Capture second matrix
        // ----------------------------------------

        $display("\n[TEST 4] Capture new matrix");

        @(negedge clk);

        en = 1;

@(posedge clk);
        #1;

        check_outputs(2);

        $display("Second matrix capture passed.");

// ----------------------------------------
        // 5. Capture third matrix
        // ----------------------------------------

        $display("\n[TEST 5] Repeated capture");

        @(negedge clk);

        for (int i = 0; i <TOTAL; i++) begin
            data_in[i] = test_value(i, 3);
        end

@(posedge clk);
        #1;

        check_outputs(3);

        $display("Repeated capture passed.");

// ----------------------------------------
        // PASS
        // ----------------------------------------

$display("\n======================================");
        $display("     ALL RESULTS BUFFER TESTS PASSED");
        $display("======================================\n");

        $finish;

    end

// --------------------------------------------
    // Timeout
    // --------------------------------------------

initial begin
        #10000;
        $fatal(1, "Simulation timeout!");
    end

endmodule