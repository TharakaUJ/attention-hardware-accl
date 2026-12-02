// tb_smx -- unit test of the softmax unit (smx_unit + smx_exp + smx_div + attn_mem).
//
// Each case in vec/smx/params.txt ("base rows") is a full memory image with random score
// rows (wide, narrow, all equal, one-hot, ties, extremes ...) before and the image the
// reference model predicts after the in-place softmax; the whole memory is compared.
`timescale 1ns/1ps
`include "attn_defs.vh"

module tb_smx;
    parameter VEC = "vec/smx";

    reg clk = 0;
    reg resetn = 0;
    always #10 clk = ~clk;

    reg                start = 0;
    reg  [`ADDR_W-1:0] base;
    reg  [4:0]         rows;
    wire               busy, done, s_wr_en;
    wire [`ADDR_W-1:0] s_rd_addr, s_wr_addr;
    wire [255:0]       rd_data, s_wr_data;

    reg                tb_we = 0;
    reg  [`ADDR_W-1:0] tb_waddr = 0, tb_raddr = 0;
    reg  [255:0]       tb_wdata = 0;

    attn_mem mem (
        .clk(clk),
        .we(tb_we | s_wr_en), .we_lane(16'hffff),
        .waddr(tb_we ? tb_waddr : s_wr_addr),
        .wdata(tb_we ? tb_wdata : s_wr_data),
        .raddr_a(busy ? s_rd_addr : tb_raddr), .rdata_a(rd_data),
        .raddr_b({`ADDR_W{1'b0}}), .rdata_b());

    smx_unit dut (
        .clk(clk), .resetn(resetn), .start(start), .base(base), .rows(rows),
        .busy(busy), .done(done), .rd_addr(s_rd_addr), .rd_data(rd_data),
        .wr_en(s_wr_en), .wr_addr(s_wr_addr), .wr_data(s_wr_data));

    reg [15:0] img [0:`NWORDS*16-1];
    reg [15:0] exp_img [0:`NWORDS*16-1];
    reg [8*128-1:0] fname;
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
                    if (rd_data[16*l +: 16] !== exp_img[w*16 + l]) begin
                        bad = bad + 1;
                        if (bad <= 4)
                            $display("  case %0d: word %0d lane %0d  got %0d expected %0d",
                                     case_no, w, l, rd_data[16*l +: 16], exp_img[w*16 + l]);
                    end
                end
            end
            errors = errors + bad;
        end
    endtask

    integer fd, n, r, cyc;
    initial begin
        fd = $fopen({VEC, "/params.txt"}, "r");
        if (fd == 0) begin $display("TB_RESULT tb_smx FAIL cannot open %0s/params.txt", VEC); $finish; end
        repeat (4) @(posedge clk);
        #1 resetn = 1;
        repeat (2) @(posedge clk);

        n = 0;
        r = $fscanf(fd, "%d %d\n", base, rows);
        while (r == 2) begin
            $sformat(fname, "%0s/case%0d_in.hex", VEC, n);
            $readmemh(fname, img);
            $sformat(fname, "%0s/case%0d_out.hex", VEC, n);
            $readmemh(fname, exp_img);
            load_image;
            cyc = 0;
            start = 1; @(posedge clk); #1 start = 0;
            while (!done && cyc < 100000) begin @(posedge clk); #1; cyc = cyc + 1; end
            if (!done) begin errors = errors + 1; $display("  TIMEOUT"); end
            @(posedge clk); #1;
            $display("case %0d: base %0d rows %0d  %0d cycles", n, base, rows, cyc);
            check_image(n);
            n = n + 1;
            r = $fscanf(fd, "%d %d\n", base, rows);
        end
        cases = n;
        $display("TB_RESULT tb_smx %0s errors=%0d cases=%0d checks=%0d",
                 (errors == 0 && cases > 0) ? "PASS" : "FAIL", errors, cases, checks);
        $finish;
    end
endmodule
