`timescale 1ns/1ps

module tb_tile_buffer;

    localparam int DATA_WIDTH     = 8;
    localparam int BUS_WIDTH      = 32;
    localparam int HEIGHT         = 4;
    localparam int LENGTH         = 4;
    localparam int TOTAL_CYCLES   = HEIGHT + LENGTH - 1;

    localparam int ELEMS_PER_WORD = BUS_WIDTH / DATA_WIDTH;
    localparam int NUM_WORDS      = (HEIGHT * LENGTH * DATA_WIDTH) / BUS_WIDTH;

    // The DUT only supports tiles that fill whole bus words
    initial begin
        if ((HEIGHT * LENGTH * DATA_WIDTH) % BUS_WIDTH != 0)
            $fatal(1, "HEIGHT*LENGTH*DATA_WIDTH must be a multiple of BUS_WIDTH");
    end

    logic clk;
    logic rst_n;
    logic en;
    logic read_start;

    logic [NUM_WORDS-1:0] write_en;
    logic [NUM_WORDS-1:0][BUS_WIDTH-1:0] data_in;

    logic [HEIGHT-1:0][DATA_WIDTH-1:0] data_out;
    logic read_done;

    tile_buffer #(
        .DATA_WIDTH(DATA_WIDTH),
        .BUS_WIDTH(BUS_WIDTH),
        .BUFFER_HEIGHT(HEIGHT),
        .BUFFER_LENGTH(LENGTH)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .read_start(read_start),
        .write_en(write_en),
        .data_in(data_in),
        .data_out(data_out),
        .read_done(read_done)
    );

    // Same inputs with TRANSPOSE=1: the stored tile is the transpose
    logic [HEIGHT-1:0][DATA_WIDTH-1:0] data_out_t;
    logic read_done_t;

    tile_buffer #(
        .DATA_WIDTH(DATA_WIDTH),
        .BUS_WIDTH(BUS_WIDTH),
        .BUFFER_HEIGHT(HEIGHT),
        .BUFFER_LENGTH(LENGTH),
        .TRANSPOSE(1)
    ) dut_t (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .read_start(read_start),
        .write_en(write_en),
        .data_in(data_in),
        .data_out(data_out_t),
        .read_done(read_done_t)
    );

    logic [BUS_WIDTH-1:0] word;

    initial clk = 0;
    always #5 clk = ~clk;

    // --------------------------------------------
    // Expected tile values
    //
    //  1  2  3  4
    //  5  6  7  8
    //  9 10 11 12
    // 13 14 15 16
    //
    // Packed 4 elements per 32-bit word:
    //   word w, byte j (LSB first) = element w*4 + j
    // --------------------------------------------

    function automatic logic [DATA_WIDTH-1:0] expected_value(
        input int row,
        input int col
    );
        expected_value = row * LENGTH + col + 1;
    endfunction

    task automatic check_cycle(input int cycle);

        int col;
        logic [DATA_WIDTH-1:0] expected;

        begin
            if (read_done_t !== read_done)
                $fatal(1, "Transposed read_done differs at cycle %0d", cycle);

            for (int row = 0; row < HEIGHT; row++) begin

                col = cycle - row;

                if ((col >= 0) && (col < LENGTH))
                    expected = expected_value(row, col);
                else
                    expected = '0;

                if (data_out_t[row] !== ((col >= 0 && col < LENGTH) ? expected_value(col, row) : 8'd0))
                    $fatal(1, "Transpose mismatch: cycle=%0d row=%0d got=%0d",
                           cycle, row, data_out_t[row]);

                if (data_out[row] !== expected) begin
                    $error(
                        "Mismatch: cycle=%0d row=%0d got=%0d expected=%0d",
                        cycle, row, data_out[row], expected
                    );
                    $fatal;
                end
            end
        end

    endtask


    initial begin

        rst_n = 0;
        en = 0;
        read_start = 0;

        write_en = '0;

        for (int w = 0; w < NUM_WORDS; w++)
            data_in[w] = '0;

        // ----------------------------------------
        // 1. Reset
        // ----------------------------------------

        $display("\n[TEST 1] Reset");

        repeat (3) @(posedge clk);
        @(negedge clk);

        rst_n = 1;

        @(posedge clk);
        #1;

        for (int i = 0; i < HEIGHT; i++) begin
            if (data_out[i] !== 0)
                $fatal(1, "Reset failed: data_out[%0d]", i);
        end

        if (read_done !== 0)
            $fatal(1, "Reset failed: read_done");

        $display("Reset passed.");

        // ----------------------------------------
        // 2. Load tile (bus-packed)
        // ----------------------------------------

        $display("\n[TEST 2] Loading tile (%0d words of %0d bits)", NUM_WORDS, BUS_WIDTH);

        @(negedge clk);

        for (int w = 0; w < NUM_WORDS; w++) begin
            write_en[w] = 1;
            for (int j = 0; j < ELEMS_PER_WORD; j++) begin
                int k;
                k = w * ELEMS_PER_WORD + j;
                word[j*DATA_WIDTH +: DATA_WIDTH] = expected_value(k / LENGTH, k % LENGTH);
            end
            data_in[w] = word;
        end

        @(posedge clk);
        #1;

        @(negedge clk);

        write_en = '0;

        $display("Tile loaded successfully.");

        // ----------------------------------------
        // 3. Start reading
        // ----------------------------------------

        $display("\n[TEST 3] Starting skewed readout");

        read_start = 1;

        @(posedge clk);
        #1;

        if (read_done !== 0)
            $fatal(1, "Unexpected read_done at start");

        // Start must clear previous outputs
        for (int i = 0; i < HEIGHT; i++) begin
            if (data_out[i] !== 0)
                $fatal(1, "Output not cleared at read_start");
        end

        @(negedge clk);

        read_start = 0;
        en = 1;

        // ----------------------------------------
        // 4. Check first cycle
        // ----------------------------------------

        $display("\n[TEST 4] Checking skewed wavefront");

        @(posedge clk);
        #1;

        check_cycle(0);

        $display("Cycle 0 passed.");

        // ----------------------------------------
        // 5. Check pause functionality
        // ----------------------------------------

        $display("\n[TEST 5] Checking pause/resume");

        @(negedge clk);
        en = 0;

        @(posedge clk);
        #1;

        // Outputs should hold their previous values
        check_cycle(0);

        if (read_done !== 0)
            $fatal(1, "read_done asserted during pause");

        $display("Pause passed.");

        @(negedge clk);
        en = 1;

        // ----------------------------------------
        // 6. Check remaining wavefront cycles
        // ----------------------------------------

        for (int cycle = 1; cycle < TOTAL_CYCLES; cycle++) begin

            @(posedge clk);
            #1;

            check_cycle(cycle);

            $write("Cycle %0d: ", cycle);

            for (int row = 0; row < HEIGHT; row++) begin
                $write("%3d ", data_out[row]);
            end

            $display("");

            if (cycle == TOTAL_CYCLES-1) begin
                if (read_done !== 1)
                    $fatal(1, "read_done missing on final cycle");
            end else begin
                if (read_done !== 0)
                    $fatal(1, "read_done asserted too early");
            end

        end

        $display("Wavefront passed.");

        // ----------------------------------------
        // 7. Check completion
        // ----------------------------------------

        $display("\n[TEST 7] Checking completion");

        @(posedge clk);
        #1;

        if (read_done !== 0)
            $fatal(1, "read_done should be a one-cycle pulse");

        // Outputs must remain unchanged
        check_cycle(TOTAL_CYCLES-1);

        $display("Completion passed.");

        // ----------------------------------------
        // 8. Check new read sequence
        // ----------------------------------------

        $display("\n[TEST 8] Checking restart");

        @(negedge clk);

        read_start = 1;

        @(posedge clk);
        #1;

        for (int i = 0; i < HEIGHT; i++) begin
            if (data_out[i] !== 0)
                $fatal(1, "Restart failed: output not cleared");
        end

        if (read_done !== 0)
            $fatal(1, "Restart failed: read_done");

        @(negedge clk);
        read_start = 0;

        $display("Restart passed.");

        // ----------------------------------------
        // PASS
        // ----------------------------------------

        $display("\n======================================");
        $display("       ALL TESTS PASSED");
        $display("======================================\n");

        $finish;

    end

    // --------------------------------------------
    // Timeout protection
    // --------------------------------------------

    initial begin
        #10000;
        $fatal(1, "Simulation timeout!");
    end

endmodule