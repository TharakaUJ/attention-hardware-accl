// tb_attn -- system test of the whole attention accelerator through its bus interface, driven
// exactly like the CPU will drive it (load W and X, write CTRL, poll STATUS, read O back).
//
//   1. register / memory-window checks (ID, full-window write+read-back, 16-bit stores,
//      out-of-range accesses)
//   2. the real trained-model cases data/case0..4: O must equal golden.hex bit for bit and stay
//      within TOL_FLOAT LSB of the float64 attention (golden_float.hex); the outputs are
//      also written to out/case<n>_O.hex and case 0 is dumped to out/attn_case0.vcd
//   3. random cases vec/sys/case*: bit-exact against the model (random weights, saturating
//      and degenerate inputs)
//   4. behaviour while running: a window read issued right after start stalls until the run
//      is finished and returns the final data; a second start is ignored; the run length is
//      data independent
`timescale 1ns/1ps
`include "attn_defs.vh"

module tb_attn;
    parameter DATA = "../data";
    parameter VEC  = "vec/sys";
    parameter TOL_FLOAT = 3;

    reg clk = 0;
    reg resetn = 0;
    always #10 clk = ~clk;

    reg         valid = 0;
    reg  [16:0] addr = 0;
    reg  [31:0] wdata = 0;
    reg  [3:0]  wstrb = 0;
    wire        ready, busy, finished;
    wire [31:0] rdata;

    attn_accel dut (
        .clk(clk), .resetn(resetn),
        .bus_valid(valid), .bus_ready(ready), .bus_addr(addr), .bus_wdata(wdata),
        .bus_wstrb(wstrb), .bus_rdata(rdata), .busy(busy), .finished(finished));

    localparam CSR = 17'h10000;
    localparam [16:0] B_WQ = `W_WQ * 32, B_WK = `W_WK * 32, B_WV = `W_WV * 32, B_X = `W_X * 32,
                      B_O = `W_O * 32, B_S = `W_S * 32;

    integer errors = 0, checks = 0;

    // ---- bus master (PicoRV32-style handshake: valid is held until ready) ---------------
    task bus_write;
        input [16:0] a; input [31:0] d; input [3:0] s;
        begin
            valid = 1; addr = a; wdata = d; wstrb = s;
            @(posedge clk);
            while (!ready) @(posedge clk);
            #1 valid = 0; wstrb = 0;
        end
    endtask

    task bus_read;
        input [16:0] a; output [31:0] d;
        begin
            valid = 1; addr = a; wstrb = 0;
            @(posedge clk);
            while (!ready) @(posedge clk);
            d = rdata;
            #1 valid = 0;
        end
    endtask

    task expect32;
        input [255:0] what; input [31:0] got; input [31:0] want;
        begin
            checks = checks + 1;
            if (got !== want) begin
                errors = errors + 1;
                $display("  %0s: got %08x expected %08x", what, got, want);
            end
        end
    endtask

    // ---- helpers -----------------------------------------------------------------------
    reg [15:0] stage [0:4095];
    reg [15:0] gold  [0:1023];
    reg [15:0] gfl   [0:1023];
    reg [8*128-1:0] fname;

    task load_stage;                       // copy stage[0 .. n-1] into the window at byte address base
        input [16:0] base; input integer n;
        integer i;
        begin
            for (i = 0; i < n; i = i + 2) bus_write(base + 2 * i, {stage[i+1], stage[i]}, 4'hf);
        end
    endtask

    task load_file;
        input [16:0] base; input integer n; input [8*128-1:0] name;
        begin
            $readmemh(name, stage, 0, n - 1);
            load_stage(base, n);
        end
    endtask

    task load_weights;
        input [8*64-1:0] dir;
        begin
            $sformat(fname, "%0s/wq.hex", dir); load_file(B_WQ, 4096, fname);
            $sformat(fname, "%0s/wk.hex", dir); load_file(B_WK, 4096, fname);
            $sformat(fname, "%0s/wv.hex", dir); load_file(B_WV, 4096, fname);
        end
    endtask

    reg [31:0] st, cyc_reg;
    integer run_cycles, ref_cycles = 0;

    task run_and_wait;                     // start, poll STATUS until finished
        integer guard;
        begin
            bus_write(CSR + 0, 32'd1, 4'hf);
            guard = 0; st = 0;
            while (!st[1] && guard < 200000) begin bus_read(CSR + 4, st); guard = guard + 1; end
            if (!st[1]) begin errors = errors + 1; $display("  TIMEOUT waiting for finished"); end
            bus_read(CSR + 8, cyc_reg);
            run_cycles = cyc_reg;
            // run length must not depend on the data
            if (ref_cycles == 0) ref_cycles = run_cycles;
            checks = checks + 1;
            if (run_cycles != ref_cycles) begin
                errors = errors + 1; $display("  cycle count %0d differs from %0d", run_cycles, ref_cycles);
            end
        end
    endtask

    integer fo;
    // read O, compare with gold[] (exact) and gfl[] (tolerance, if check_float)
    task check_output;
        input integer case_no; input check_float;
        integer i, bad, maxd, d;
        reg [31:0] w;
        reg signed [15:0] lo, hi;
        begin
            bad = 0; maxd = 0;
            $sformat(fname, "out/case%0d_O.hex", case_no);
            fo = $fopen(fname, "w");
            for (i = 0; i < 1024; i = i + 2) begin
                bus_read(B_O + 2 * i, w);
                if (fo != 0) $fwrite(fo, "%04x\n%04x\n", w[15:0], w[31:16]);
                checks = checks + 2;
                if (w[15:0] !== gold[i] || w[31:16] !== gold[i+1]) begin
                    bad = bad + 1;
                    if (bad <= 4) $display("  case %0d: O[%0d..] got %04x %04x expected %04x %04x",
                                           case_no, i, w[15:0], w[31:16], gold[i], gold[i+1]);
                end
                if (check_float) begin
                    lo = w[15:0]; hi = w[31:16];
                    d = lo - $signed(gfl[i]);   if (d < 0) d = -d; if (d > maxd) maxd = d;
                    d = hi - $signed(gfl[i+1]); if (d < 0) d = -d; if (d > maxd) maxd = d;
                end
            end
            if (fo != 0) $fclose(fo);
            errors = errors + bad;
            if (check_float) begin
                checks = checks + 1;
                if (maxd > TOL_FLOAT) begin
                    errors = errors + 1; $display("  case %0d: max |O - float64| = %0d LSB > %0d", case_no, maxd, TOL_FLOAT);
                end
                $display("case %0d: %0d cycles, bit-exact mismatching words %0d, max |O - float64| = %0d LSB",
                         case_no, run_cycles, bad, maxd);
            end else
                $display("case %0d (random): %0d cycles, mismatching words %0d", case_no, run_cycles, bad);
        end
    endtask

    // ---- main --------------------------------------------------------------------------
    integer n, k, ncases, fd, r, i;
    reg [31:0] v;
    initial begin
        repeat (4) @(posedge clk);
        #1 resetn = 1;
        repeat (3) @(posedge clk);
        #1;

        // ---- 1. registers and memory window ----
        bus_read(CSR + 12, v); expect32("ID", v, 32'ha77e0001);
        bus_read(CSR + 4, v);  expect32("STATUS idle", v, 32'd0);
        for (i = 0; i < 4096; i = i + 1) stage[i] = (i * 40503 + 7) ^ (i >> 3);
        load_stage(B_WQ, 4096); load_stage(B_X, 1024);          // 32-bit writes
        for (i = 0; i < 4096; i = i + 2) begin
            bus_read(B_WQ + 2 * i, v); expect32("window read-back WQ", v, {stage[i+1], stage[i]});
        end
        for (i = 0; i < 1024; i = i + 2) begin
            bus_read(B_X + 2 * i, v);  expect32("window read-back X", v, {stage[i+1], stage[i]});
        end
        bus_write(B_S, 32'h11112222, 4'hf);                     // 16-bit stores update one element only
        bus_write(B_S, 32'hdead3333, 4'b0011);
        bus_read(B_S, v);  expect32("sh low", v, 32'h11113333);
        bus_write(B_S, 32'h4444beef, 4'b1100);
        bus_read(B_S, v);  expect32("sh high", v, 32'h44443333);
        bus_write(B_S, 32'hffffffff, 4'b0001);                  // byte stores are ignored
        bus_read(B_S, v);  expect32("sb ignored", v, 32'h44443333);
        bus_write(17'h0ffe0, 32'h12345678, 4'hf);               // beyond the 1104 words: ignored
        bus_read(17'h0ffe0, v); expect32("out of range read", v, 32'd0);
        bus_read(B_WQ, v); expect32("no aliasing", v, {stage[1], stage[0]});

        // ---- 2. real trained-model cases ----
        $sformat(fname, "%0s/weights", DATA);
        load_weights(fname);
        for (n = 0; n < 5; n = n + 1) begin
            $sformat(fname, "%0s/case%0d/x.hex", DATA, n);          load_file(B_X, 1024, fname);
            $sformat(fname, "%0s/case%0d/golden.hex", DATA, n);       $readmemh(fname, gold);
            $sformat(fname, "%0s/case%0d/golden_float.hex", DATA, n); $readmemh(fname, gfl);
            if (n == 0) begin $dumpfile("out/attn_case0.vcd"); $dumpvars(1, tb_attn);
                $dumpvars(1, dut.ctrl); $dumpvars(1, dut.engine); $dumpvars(1, dut.softmax); end
            run_and_wait;
            if (n == 0) $dumpoff;
            check_output(n, 1);
        end

        // ---- 3. random cases (weights change every time) ----
        $sformat(fname, "%0s/ncases.txt", VEC);
        fd = $fopen(fname, "r"); r = $fscanf(fd, "%d", ncases); $fclose(fd);
        for (n = 0; n < ncases; n = n + 1) begin
            $sformat(fname, "%0s/case%0d", VEC, n);
            load_weights(fname);
            $sformat(fname, "%0s/case%0d/x.hex", VEC, n);      load_file(B_X, 1024, fname);
            $sformat(fname, "%0s/case%0d/golden.hex", VEC, n); $readmemh(fname, gold);
            run_and_wait;
            check_output(100 + n, 0);
        end

        // ---- 4. behaviour while running ----
        $sformat(fname, "%0s/weights", DATA);               load_weights(fname);
        $sformat(fname, "%0s/case1/x.hex", DATA);           load_file(B_X, 1024, fname);
        $sformat(fname, "%0s/case1/golden.hex", DATA);      $readmemh(fname, gold);
        bus_write(CSR + 0, 32'd1, 4'hf);
        bus_read(CSR + 4, v);   expect32("STATUS while running", v, 32'd1);
        bus_write(CSR + 0, 32'd1, 4'hf);                     // ignored: no restart
        bus_read(B_O, v);                                    // stalls until the run is over
        expect32("stalled read returns final O[0..1]", v, {gold[1], gold[0]});
        bus_read(CSR + 4, v);   expect32("STATUS after stalled read", v, 32'd2);
        bus_read(CSR + 8, v);   expect32("cycles unchanged by the extra start", v, ref_cycles);
        run_and_wait;                                        // a second run on the same data
        check_output(200, 0);

        $display("accelerator run length: %0d cycles (data independent)", ref_cycles);
        $display("TB_RESULT tb_attn %0s errors=%0d checks=%0d",
                 (errors == 0) ? "PASS" : "FAIL", errors, checks);
        $finish;
    end

    // watchdog
    initial begin
        #400000000;
        $display("TB_RESULT tb_attn FAIL watchdog");
        $finish;
    end
endmodule
