`timescale 1ps/1ps

// Self-checking bench for the requantization unit. One sub-bench per LANES value.
module tb_quantizer_lanes #(parameter int LANES = 4) (
    input  logic clk,
    output logic done,
    output int   errors
);
    localparam int NE = 16, G = NE / LANES;

    logic rst_n = 0, start = 0, relu = 0, busy;
    logic [31:0] multiplier = 0;
    logic [5:0]  shift = 0;
    logic [7:0]  zero_point = 0;
    logic [NE-1:0][31:0] acc_in = '0;
    logic [3:0][31:0]    q_out;

    quantizer #(.ARRAY_SIZE(4), .LANES(LANES)) dut (.*);

    function automatic int golden(int acc, int m, int sh, int zp, bit rl);
        longint prod, r, lo;
        prod = longint'(acc) * longint'(m);
        if (sh == 0) r = prod;
        else         r = (prod + (64'sd1 <<< (sh - 1))) >>> sh;
        r  = r + longint'(zp);
        lo = rl ? longint'(zp) : -128;
        if (r < lo)  r = lo;
        if (r > 127) r = 127;
        return int'(r);
    endfunction

    int acc_v [0:NE-1];
    int cycles;

    function automatic logic [3:0][31:0] expected(int m, int sh, int zp, bit rl);
        logic [3:0][31:0] e;
        for (int r = 0; r < 4; r++) begin
            logic [31:0] w;
            for (int c = 0; c < 4; c++) w[8*c +: 8] = 8'(golden(acc_v[r*4 + c], m, sh, zp, rl));
            e[r] = w;
        end
        return e;
    endfunction

    task automatic fail(string msg);
        errors++;
        if (errors < 20) $display("FAIL [L=%0d] %s (t=%0t)", LANES, msg, $time);
    endtask

    // one full run with timing checks
    task automatic run_one(int m, int sh, int zp, bit rl, bit poke_start = 0);
        logic [3:0][31:0] e, hold;
        e = expected(m, sh, zp, rl);
        @(negedge clk);
        if (busy !== 1'b0) fail("busy not low before start");
        for (int i = 0; i < NE; i++) acc_in[i] = acc_v[i];
        multiplier = m; shift = 6'(sh); zero_point = 8'(zp); relu = rl;
        start = 1;
        @(negedge clk);
        start = 0;
        if (busy !== 1'b1) fail("busy not high the cycle after start");
        cycles = 1;
        while (busy === 1'b1 && cycles < 100) begin
            if (poke_start && cycles == 2) start = 1; else start = 0;
            @(negedge clk);
            if (busy === 1'b1) cycles++;
        end
        start = 0;
        if (cycles != G + 2) fail($sformatf("busy lasted %0d cycles, expected %0d", cycles, G + 2));
        if (q_out !== e) fail($sformatf("q_out %h expected %h (m=%0d sh=%0d zp=%0d relu=%0d)", q_out, e, m, sh, zp, rl));
        hold = q_out;
        // inputs change after done: q_out must not move
        for (int i = 0; i < NE; i++) acc_in[i] = $urandom;
        multiplier = $urandom; shift = 6'($urandom); zero_point = 8'($urandom); relu = 1'($urandom);
        repeat (3) @(negedge clk);
        if (q_out !== hold) fail("q_out changed after done");
        if (busy !== 1'b0) fail("busy not low after done");
    endtask

    localparam int NS = 16;
    int special [0:NS-1];
    int mults  [0:6];
    int shifts [0:8];
    int zps    [0:4];

    task automatic init_tables();
        int sp [0:NS-1];
        int ml [0:6];
        int sf [0:8];
        int zz [0:4];
        sp[0]=0; sp[1]=1; sp[2]=-1; sp[3]=2; sp[4]=-2; sp[5]=3; sp[6]=-3; sp[7]=127;
        sp[8]=128; sp[9]=-128; sp[10]=-129; sp[11]=255; sp[12]=1000; sp[13]=-1000;
        sp[14]=32'sh7FFFFFFF; sp[15]=32'sh80000000;
        for (int i = 0; i < NS; i++) special[i] = sp[i];
        ml[0]=1; ml[1]=-1; ml[2]=3; ml[3]=-5; ml[4]=32'sh7FFFFFFF; ml[5]=32'sh80000000; ml[6]=65536;
        for (int i = 0; i < 7; i++) mults[i] = ml[i];
        sf[0]=0; sf[1]=1; sf[2]=2; sf[3]=7; sf[4]=8; sf[5]=15; sf[6]=31; sf[7]=32; sf[8]=62;
        for (int i = 0; i < 9; i++) shifts[i] = sf[i];
        zz[0]=0; zz[1]=5; zz[2]=-7; zz[3]=127; zz[4]=-128;
        for (int i = 0; i < 5; i++) zps[i] = zz[i];
    endtask

    initial begin
        errors = 0; done = 0;
        init_tables();
        repeat (3) @(negedge clk);
        rst_n = 1;
        repeat (2) @(negedge clk);

        // ---- directed ----
        for (int mi = 0; mi < 7; mi++)
         for (int si = 0; si < 9; si++)
          for (int zi = 0; zi < 5; zi++)
           for (int rl = 0; rl < 2; rl++)
            for (int k = 0; k < NS; k += 3) begin
                for (int i = 0; i < NE; i++) acc_v[i] = special[(i + k) % NS];
                run_one(mults[mi], shifts[si], zps[zi], bit'(rl));
            end

        // rounding ties, positive and negative, at several shifts
        for (int sh = 1; sh < 20; sh++)
            for (int j = -6; j <= 6; j++) begin
                for (int i = 0; i < NE; i++) acc_v[i] = (j * (1 << sh) + (1 << (sh - 1))) / 1 + (i % 3 - 1);
                run_one(1, sh, 0, 0);
            end
        // exact ties: acc = (2j+1) * 2^(sh-1), M = 1
        for (int sh = 1; sh < 12; sh++) begin
            for (int i = 0; i < NE; i++) acc_v[i] = (2 * (i - 8) + 1) * (1 << (sh - 1));
            run_one(1, sh, 0, 0);
            run_one(-1, sh, 3, 0);
        end

        // start pulse while busy is ignored
        for (int i = 0; i < NE; i++) acc_v[i] = (i - 8) * 1000;
        run_one(3000, 14, 2, 0, 1);

        // ---- random ----
        for (int n = 0; n < 6000; n++) begin
            int m, sh, zp;
            bit rl;
            rl = 1'($urandom);
            zp = int'($urandom_range(255)) - 128;
            if (n % 2) begin                           // typical network values
                for (int i = 0; i < NE; i++) acc_v[i] = int'($urandom_range(131071)) - 65536;
                m  = int'($urandom);
                sh = 24 + $urandom_range(22);
            end else begin                             // anything goes
                for (int i = 0; i < NE; i++) acc_v[i] = $urandom;
                m  = $urandom;
                sh = $urandom_range(62);
            end
            run_one(m, sh, zp, rl);
        end
        done = 1;
    end
endmodule

module tb_quantizer;
    logic clk = 0;
    always #5 clk = ~clk;

    logic d1, d4, d16;
    int   e1, e4, e16;

    tb_quantizer_lanes #(.LANES(1))  u1  (.clk, .done(d1),  .errors(e1));
    tb_quantizer_lanes #(.LANES(4))  u4  (.clk, .done(d4),  .errors(e4));
    tb_quantizer_lanes #(.LANES(16)) u16 (.clk, .done(d16), .errors(e16));

    initial begin
        wait (d1 && d4 && d16);
        if (e1 + e4 + e16 == 0) $display("PASS");
        else $fatal(1, "%0d errors (L1=%0d L4=%0d L16=%0d)", e1 + e4 + e16, e1, e4, e16);
        $finish;
    end

    initial begin
        #2000000000;
        $fatal(1, "global timeout");
    end
endmodule
