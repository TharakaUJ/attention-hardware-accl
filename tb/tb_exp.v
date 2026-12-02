// tb_exp -- exhaustive test of the exp unit: all 65536 possible inputs d against the
// reference model (vec/exp_all.hex).  Run twice: streaming back to back, and with random
// gaps in the input valid, to check the pipeline's valid handling and ordering.
`timescale 1ns/1ps

module tb_exp;
    reg clk = 0;
    reg resetn = 0;
    always #10 clk = ~clk;

    reg         in_vld = 0;
    reg  [15:0] in_d = 0;
    wire        out_vld;
    wire [15:0] out_e;

    smx_exp dut (.clk(clk), .resetn(resetn), .in_vld(in_vld), .in_d(in_d),
                 .out_vld(out_vld), .out_e(out_e));

    reg [15:0] expv [0:65535];
    integer errors = 0, got = 0, checks = 0, pass_no, d, lat;

    // output checker: results must come out in input order
    always @(posedge clk) if (out_vld) begin
        checks = checks + 1;
        if (out_e !== expv[got]) begin
            errors = errors + 1;
            if (errors <= 8) $display("  d=%0d: got %0d expected %0d", got, out_e, expv[got]);
        end
        got = got + 1;
    end

    initial begin
        $readmemh("vec/exp_all.hex", expv);
        repeat (4) @(posedge clk);
        #1 resetn = 1;
        repeat (2) @(posedge clk);

        for (pass_no = 0; pass_no < 2; pass_no = pass_no + 1) begin
            got = 0;
            d = 0;
            while (d < 65536) begin
                #1;
                if (pass_no == 0 || ($random & 3) != 0) begin
                    in_vld = 1; in_d = d[15:0]; d = d + 1;
                end else begin
                    in_vld = 0; in_d = $random;
                end
                @(posedge clk);
            end
            #1 in_vld = 0;
            repeat (8) @(posedge clk);
            if (got != 65536) begin
                errors = errors + 1;
                $display("  pass %0d: received %0d results instead of 65536", pass_no, got);
            end
        end

        // latency check: one isolated input -> result exactly 3 cycles later
        got = 65535;                       // checker will compare against expv[65535] -> use d = 65535
        #1 in_vld = 1; in_d = 16'hffff; @(posedge clk); #1 in_vld = 0;
        lat = 0;
        while (!out_vld && lat < 10) begin @(posedge clk); #1; lat = lat + 1; end
        if (lat != 2) begin errors = errors + 1; $display("  latency check failed (%0d)", lat); end

        $display("TB_RESULT tb_exp %0s errors=%0d checks=%0d",
                 (errors == 0 && checks >= 2 * 65536) ? "PASS" : "FAIL", errors, checks);
        $finish;
    end
endmodule
