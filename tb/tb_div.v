// tb_div -- test of the sequential divider against integer division from the model.
// vec/div.txt holds "num den quo" per line (decimal), quo = floor(num * 2^15 / den).
`timescale 1ns/1ps

module tb_div;
    reg clk = 0;
    reg resetn = 0;
    always #10 clk = ~clk;

    reg         start = 0;
    reg  [15:0] num = 0;
    reg  [19:0] den = 1;
    wire        done;
    wire [15:0] quo;

    smx_div dut (.clk(clk), .resetn(resetn), .start(start), .num(num), .den(den),
                 .done(done), .quo(quo));

    integer fd, r, n_num, n_den, n_quo, cycles, errors = 0, checks = 0;

    initial begin
        fd = $fopen("vec/div.txt", "r");
        if (fd == 0) begin $display("TB_RESULT tb_div FAIL cannot open vec/div.txt"); $finish; end
        repeat (4) @(posedge clk);
        #1 resetn = 1;
        repeat (2) @(posedge clk);

        r = $fscanf(fd, "%d %d %d\n", n_num, n_den, n_quo);
        while (r == 3) begin
            #1 num = n_num; den = n_den; start = 1;
            @(posedge clk); #1 start = 0;
            // a second start while busy must be ignored (change the operands to prove it)
            num = ~num; den = den + 1;
            cycles = 0;
            while (!done && cycles < 40) begin @(posedge clk); #1; cycles = cycles + 1; end
            checks = checks + 1;
            if (!done || quo !== n_quo[15:0] || cycles != 16) begin
                errors = errors + 1;
                if (errors <= 8)
                    $display("  %0d / %0d : got %0d expected %0d (%0d cycles)", n_num, n_den, quo, n_quo, cycles);
            end
            @(posedge clk);
            r = $fscanf(fd, "%d %d %d\n", n_num, n_den, n_quo);
        end
        $display("TB_RESULT tb_div %0s errors=%0d checks=%0d",
                 (errors == 0 && checks > 0) ? "PASS" : "FAIL", errors, checks);
        $finish;
    end
endmodule
