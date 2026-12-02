// tb_mm -- unit test of the matrix-multiply engine (mm_engine + mm_dot16 + attn_mem).
//
// Every case in vec/mm/params.txt is a full memory image before (case<n>_in.hex) and the
// image the reference model predicts afterwards (case<n>_out.hex).  The test loads the
// image, runs one engine job with random shape / shift, then compares the *whole* memory,
// so stray writes outside the result region are caught as well.  It also checks that the
// engine really streams one word pair per cycle (cycles ~ rows*cols*2^ksh).
`timescale 1ns/1ps
`include "attn_defs.vh"

module tb_mm;
    parameter VEC = "vec/mm";

    reg clk = 0;
    reg resetn = 0;
    always #10 clk = ~clk;

    // engine job
    reg                start = 0;
    reg  [`ADDR_W-1:0] base_a, base_b, base_c;
    reg  [6:0]         rows, cols;
    reg  [2:0]         ksh, csh;
    reg  [4:0]         shift;
    wire               busy, done;
    wire [`ADDR_W-1:0] a_addr, b_addr, e_wr_addr;
    wire [255:0]       a_data, b_data;
    wire               e_wr_en;
    wire [3:0]         e_wr_lane;
    wire signed [15:0] e_wr_data;

    // the testbench shares the memory write port and read port A with the engine
    reg                tb_we = 0;
    reg  [`ADDR_W-1:0] tb_waddr = 0, tb_raddr = 0;
    reg  [255:0]       tb_wdata = 0;

    attn_mem mem (
        .clk(clk),
        .we(tb_we | e_wr_en),
        .we_lane(tb_we ? 16'hffff : (16'd1 << e_wr_lane)),
        .waddr(tb_we ? tb_waddr : e_wr_addr),
        .wdata(tb_we ? tb_wdata : {16{e_wr_data}}),
        .raddr_a(busy ? a_addr : tb_raddr), .rdata_a(a_data),
        .raddr_b(b_addr),                   .rdata_b(b_data));

    mm_engine dut (
        .clk(clk), .resetn(resetn), .start(start),
        .base_a(base_a), .base_b(base_b), .base_c(base_c),
        .rows(rows), .cols(cols), .ksh(ksh), .csh(csh), .shift(shift),
        .busy(busy), .done(done), .a_addr(a_addr), .b_addr(b_addr),
        .a_data(a_data), .b_data(b_data),
        .wr_en(e_wr_en), .wr_addr(e_wr_addr), .wr_lane(e_wr_lane), .wr_data(e_wr_data));

    reg [15:0] img [0:`NWORDS*16-1];
    reg [15:0] exp_img [0:`NWORDS*16-1];
    integer errors = 0, checks = 0, cases = 0;

    task load_image;
        integer w, l;
        begin
            for (w = 0; w < `NWORDS; w = w + 1) begin
                for (l = 0; l < 16; l = l + 1) tb_wdata[16*l +: 16] = img[w*16 + l];
                tb_waddr = w; tb_we = 1;
                @(posedge clk); #1;
            end
            tb_we = 0;
        end
    endtask

    task check_image;
        input integer case_no;
        integer w, l, bad;
        begin
            bad = 0;
            for (w = 0; w < `NWORDS; w = w + 1) begin
                tb_raddr = w;
                @(posedge clk); #1;
                for (l = 0; l < 16; l = l + 1) begin
                    checks = checks + 1;
                    if (a_data[16*l +: 16] !== exp_img[w*16 + l]) begin
                        bad = bad + 1;
                        if (bad <= 4)
                            $display("  case %0d: word %0d lane %0d  got %04x expected %04x",
                                     case_no, w, l, a_data[16*l +: 16], exp_img[w*16 + l]);
                    end
                end
            end
            errors = errors + bad;
        end
    endtask

    task run_job;
        output integer cycles;
        begin
            cycles = 0;
            start = 1; @(posedge clk); #1; start = 0;
            while (!done && cycles < 100000) begin @(posedge clk); #1; cycles = cycles + 1; end
            if (!done) begin errors = errors + 1; $display("  TIMEOUT"); end
            @(posedge clk); #1;
        end
    endtask

    integer fd, n, r, cyc, expected_min;
    reg [8*128-1:0] fname;
    initial begin
        fd = $fopen({VEC, "/params.txt"}, "r");
        if (fd == 0) begin $display("TB_RESULT tb_mm FAIL cannot open %0s/params.txt", VEC); $finish; end
        repeat (4) @(posedge clk);
        #1 resetn = 1;
        repeat (2) @(posedge clk);

        n = 0;
        r = $fscanf(fd, "%d %d %d %d %d %d %d %d\n",
                    base_a, base_b, base_c, rows, cols, ksh, csh, shift);
        while (r == 8) begin
            $sformat(fname, "%0s/case%0d_in.hex", VEC, n);
            $readmemh(fname, img);
            $sformat(fname, "%0s/case%0d_out.hex", VEC, n);
            $readmemh(fname, exp_img);
            load_image;
            run_job(cyc);
            expected_min = rows * cols * (1 << ksh);
            $display("case %0d: A@%0d B@%0d C@%0d rows %0d cols %0d ksh %0d csh %0d shift %0d  %0d cycles",
                     n, base_a, base_b, base_c, rows, cols, ksh, csh, shift, cyc);
            if (cyc < expected_min || cyc > expected_min + 12) begin
                errors = errors + 1;
                $display("  throughput check failed: %0d cycles for %0d word pairs", cyc, expected_min);
            end
            check_image(n);
            n = n + 1;
            r = $fscanf(fd, "%d %d %d %d %d %d %d %d\n",
                        base_a, base_b, base_c, rows, cols, ksh, csh, shift);
        end
        cases = n;
        $display("TB_RESULT tb_mm %0s errors=%0d cases=%0d checks=%0d",
                 (errors == 0 && cases > 0) ? "PASS" : "FAIL", errors, cases, checks);
        $finish;
    end
endmodule
