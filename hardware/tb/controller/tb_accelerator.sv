`timescale 1ps/1ps

// End-to-end test: AXI-Lite host -> controller -> AXI master -> memory model -> GEMM.
// Programs are assembled into the memory model exactly as software would write them.
module tb_accelerator;
    localparam int MB = 4, MEM = 4096, ISZ = 16;     // ISZ words = 8 instructions

    localparam logic [3:0] OP_HALT = 0, OP_LOAD_ACT = 1, OP_LOAD_WGT = 2,
                           OP_GEMM = 3, OP_STORE = 4, OP_FETCH = 5,
                           OP_REQUANT = 6, OP_STORE_Q = 7,
                           OP_LOAD_SM = 8, OP_SOFTMAX = 9, OP_STORE_P = 10;

    logic ACLK = 0, ARESETN = 0;
    always #5 ACLK = ~ACLK;

    logic [11:0] S_AWADDR = '0, S_ARADDR = '0;
    logic [31:0] S_WDATA = '0, S_RDATA;
    logic [3:0]  S_WSTRB = '1;
    logic S_AWVALID = 0, S_WVALID = 0, S_BREADY = 0, S_ARVALID = 0, S_RREADY = 0;
    logic S_AWREADY, S_WREADY, S_BVALID, S_ARREADY, S_RVALID;
    logic [1:0] S_BRESP, S_RRESP;

    logic [31:0] M_AWADDR, M_WDATA, M_ARADDR, M_RDATA;
    logic [7:0]  M_AWLEN, M_ARLEN;
    logic [2:0]  M_AWSIZE, M_ARSIZE;
    logic [1:0]  M_AWBURST, M_ARBURST, M_BRESP, M_RRESP;
    logic [3:0]  M_WSTRB;
    logic M_AWVALID, M_AWREADY, M_WLAST, M_WVALID, M_WREADY, M_BVALID, M_BREADY;
    logic M_ARVALID, M_ARREADY, M_RLAST, M_RVALID, M_RREADY;

    // QL = 2 lanes: a slower quantizer (10 cycles) than the default, so that the controller's
    // wait for it is exercised (the quantizer itself is verified for 1/4/16 lanes in tb_quantizer)
    localparam int QL = 2;
    accelerator #(.INST_BUFFER_SIZE(ISZ), .MAX_BURST(MB), .QUANT_LANES(QL)) dut (.*);

    int errors = 0;
    task automatic check(string name, logic [31:0] got, logic [31:0] exp);
        if (got !== exp) begin
            errors++;
            $display("FAIL %s: got %h, expected %h (t=%0t)", name, got, exp, $time);
        end
    endtask

    // ---------------- memory model with random stalls ----------------
    logic [31:0] mem [0:MEM-1];
    int   fail_word = -1, bursts = 0, load_bursts = 0, store_bursts = 0;
    logic rd_busy = 0, aw_seen = 0, w_seen = 0, r_valid = 0, b_valid = 0;
    logic stall_ar, stall_aw, stall_w, gap;
    int   rd_word, rd_left, wr_word, wr_len, wr_cnt;
    logic wr_bad;
    logic [31:0] wr_data [0:255];

    always_ff @(posedge ACLK) {stall_ar, stall_aw, stall_w, gap} <= 4'($urandom);

    assign M_ARREADY = !rd_busy && !stall_ar;
    assign M_RVALID  = r_valid;
    assign M_RDATA   = mem[rd_word % MEM];
    assign M_RRESP   = (rd_word == fail_word) ? 2'b10 : 2'b00;
    assign M_RLAST   = rd_left == 1;
    assign M_AWREADY = !aw_seen && !stall_aw && !b_valid;
    assign M_WREADY  = !w_seen && !stall_w && !b_valid;
    assign M_BVALID  = b_valid;
    assign M_BRESP   = wr_bad ? 2'b10 : 2'b00;

    always @(posedge ACLK) if (ARESETN) begin
        if (M_ARVALID && M_ARREADY) begin
            rd_busy <= 1; rd_word <= M_ARADDR >> 2; rd_left <= M_ARLEN + 1;
            bursts++; load_bursts++;
            check("4KB read", (int'(M_ARADDR[11:0]) + (int'(M_ARLEN) + 1) * 4) <= 4096, 1);
        end
        if (rd_busy && !r_valid && !gap) r_valid <= 1;
        if (r_valid && M_RREADY) begin
            r_valid <= 0; rd_word <= rd_word + 1; rd_left <= rd_left - 1;
            if (rd_left == 1) rd_busy <= 0;
        end

        if (M_AWVALID && M_AWREADY) begin
            aw_seen <= 1; wr_word <= M_AWADDR >> 2; wr_len <= M_AWLEN + 1;
            bursts++; store_bursts++;
            check("4KB write", (int'(M_AWADDR[11:0]) + (int'(M_AWLEN) + 1) * 4) <= 4096, 1);
        end
        if (M_WVALID && M_WREADY) begin
            wr_data[wr_cnt] <= M_WDATA;
            wr_cnt <= wr_cnt + 1;
            if (M_WLAST) w_seen <= 1;
        end
        if (aw_seen && w_seen && !b_valid && !gap) begin
            wr_bad = 0;
            for (int i = 0; i < wr_len; i++) begin
                if (wr_word + i == fail_word) wr_bad = 1;
                mem[(wr_word + i) % MEM] = wr_data[i];
            end
            b_valid <= 1;
        end
        if (b_valid && M_BREADY) begin
            b_valid <= 0; aw_seen <= 0; w_seen <= 0; wr_cnt <= 0;
        end
    end

    // ---------------- AXI-Lite host ----------------
    task automatic axil_write(logic [11:0] addr, logic [31:0] data, output logic [1:0] resp);
        @(negedge ACLK);
        S_AWADDR = addr; S_WDATA = data; S_AWVALID = 1; S_WVALID = 1;
        @(negedge ACLK);
        S_AWVALID = 0; S_WVALID = 0;
        while (!S_BVALID) @(negedge ACLK);
        resp = S_BRESP;
        S_BREADY = 1;
        @(negedge ACLK);
        S_BREADY = 0;
    endtask

    task automatic reg_write(logic [11:0] addr, logic [31:0] data);
        logic [1:0] r;
        axil_write(addr, data, r);
        check("write resp", r, 2'b00);
    endtask

    task automatic reg_read(logic [11:0] addr, output logic [31:0] data);
        @(negedge ACLK);
        S_ARADDR = addr; S_ARVALID = 1;
        @(negedge ACLK);
        S_ARVALID = 0;
        while (!S_RVALID) @(negedge ACLK);
        data = S_RDATA;
        S_RREADY = 1;
        @(negedge ACLK);
        S_RREADY = 0;
    endtask

    // ---------------- program assembly ----------------
    int pw;     // next free word of the program being written

    task automatic emit(logic [3:0] op, bit acc, int len, int word_addr);
        mem[pw]     = {op, acc, 19'b0, 8'(len)};
        mem[pw + 1] = word_addr * 4;
        pw += 2;
    endtask

    task automatic emit_rq(bit relu, int zp, int shift, logic [31:0] mult);
        mem[pw]     = {OP_REQUANT, relu, 11'b0, 8'(zp), 2'b0, 6'(shift)};
        mem[pw + 1] = mult;
        pw += 2;
    endtask

    // requantization golden model (same formula as quantizer.sv header)
    function automatic int rq(int acc, logic [31:0] m, int sh, int zp, bit rl);
        longint prod, r, lo;
        prod = longint'(acc) * longint'($signed(m));
        r = (sh == 0) ? prod : (prod + (64'sd1 <<< (sh - 1))) >>> sh;
        r = r + zp;
        lo = rl ? longint'(zp) : -128;
        if (r < lo) r = lo;
        if (r > 127) r = 127;
        return int'(r);
    endfunction

    int QM [0:15];     // requantized tile of the last model run
    task automatic model_rq(int a_tile, int b_tile, int a2, int b2, logic [31:0] m, int sh, int zp, bit rl);
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) begin
                int e = dot(a_tile, b_tile, r, c);
                if (a2 >= 0) e += dot(a2, b2, r, c);
                QM[r*4 + c] = rq(e, m, sh, zp, rl);
            end
    endtask

    // check the 16 stored bytes (4 words) at word_addr against QM
    task automatic check_q(int word_addr, string name);
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                check($sformatf("%s Q[%0d][%0d]", name, r, c), mem[word_addr + r][8*c +: 8], 32'(QM[r*4 + c]) & 32'hFF);
    endtask

    // random but mostly non-saturating requant parameters
    logic [31:0] rq_m; int rq_sh, rq_zp; bit rq_rl;
    task automatic rand_rq();
        rq_m  = $urandom_range(1 << 26, 1 << 22);
        if ($urandom_range(1)) rq_m = -rq_m;
        rq_sh = 31 + $urandom_range(4);
        rq_zp = int'($urandom_range(255)) - 128;
        rq_rl = 1'($urandom);
    endtask

    // 4x4 int8 tile, row-major, one row per word
    int T [0:5][0:15];
    task automatic put_tile(int word_addr, int t);
        for (int r = 0; r < 4; r++) begin
            logic [31:0] w;
            for (int c = 0; c < 4; c++) w[8*c +: 8] = 8'(T[t][r*4 + c]);
            mem[word_addr + r] = w;
        end
    endtask

    task automatic rand_tiles();
        for (int t = 0; t < 6; t++)
            for (int i = 0; i < 16; i++) T[t][i] = int'($urandom_range(255)) - 128;
    endtask

    function automatic int dot(int a_tile, int b_tile, int r, int c);
        int s = 0;
        for (int k = 0; k < 4; k++) s += T[a_tile][r*4 + k] * T[b_tile][k*4 + c];
        return s;
    endfunction

    task automatic emit_sm(logic [5:0] shift, logic [31:0] mult);
        mem[pw]     = {OP_SOFTMAX, 22'b0, shift};
        mem[pw + 1] = mult;
        pw += 2;
    endtask

    // softmax vectors from model/gen_softmax.py: count, then per test
    // multiplier, shift, 64 S words, 16 expected P words
    localparam int SM_PER_TEST = 2 + 64 + 16;
    logic [31:0] smv [1 + 100 * SM_PER_TEST];

    task automatic put_sm(int word_addr, int t);
        for (int i = 0; i < 64; i++) mem[word_addr + i] = smv[1 + t * SM_PER_TEST + 2 + i];
    endtask

    task automatic check_p(int word_addr, int t, string name);
        for (int i = 0; i < 16; i++)
            check($sformatf("%s P word %0d", name, i), mem[word_addr + i],
                  smv[1 + t * SM_PER_TEST + 2 + 64 + i]);
    endtask

    // ---------------- running a job ----------------
    logic [31:0] st;
    int polls_u;

    task automatic run_job(int word_addr, int len, bit exp_err, string name, bit probe_lock = 1);
        int polls;
        polls = 0;
        reg_write(12'h08, word_addr * 4);
        reg_write(12'h0C, len);
        reg_write(12'h00, 1);
        // the job is running: a second start must be refused
        // (jobs rejected on the spot are over before a second write can land)
        if (probe_lock) begin
            logic [1:0] r;
            axil_write(12'h00, 1, r);
            check({name, " start while busy"}, r, 2'b10);
        end
        do begin
            reg_read(12'h04, st);
            polls++;
        end while (!st[1] && polls < 2000);
        if (polls >= 2000) $fatal(1, "[%s] timeout", name);
        check({name, " error flag"}, st[2], exp_err);
        check({name, " busy low"}, st[0], 0);
        $display("[%s] %s (status %b)", name, (st[2] == exp_err) ? "ok" : "BAD", st[2:0]);
    endtask

    task automatic check_result(int word_addr, int a_tile, int b_tile, int a2, int b2, string name);
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++) begin
                int e = dot(a_tile, b_tile, r, c);
                if (a2 >= 0) e += dot(a2, b2, r, c);
                check($sformatf("%s C[%0d][%0d]", name, r, c), mem[word_addr + r*4 + c], 32'(e));
            end
    endtask

    // Memory map (words)
    localparam int PROG1 = 'h000, PROG2 = 'h040, PROG_ERR = 'h080;
    localparam int A0 = 'h100, B0 = 'h110, A1 = 'h120, B1 = 'h130, A2 = 'h140, B2 = 'h150;
    localparam int C1 = 'h200, C2 = 'h220, Q1 = 'h300, Q2 = 'h310;
    localparam int SM_S0 = 'h400, SM_S1 = 'h440, SM_P0 = 'h480, SM_P1 = 'h4a0;
    localparam logic [31:0] SENT = 32'hDEAD_0000;

    task automatic clear_mem();
        for (int i = 0; i < MEM; i++) mem[i] = SENT + i;
    endtask

    // chunk 1: C1 = A0*B0 + A1*B1 (accumulated), then FETCH chunk 2.  Exactly fills the buffer.
    // chunk 2: C2 = A2*B2 (fresh, accumulate off), HALT.
    task automatic build_chained();
        pw = PROG1;
        emit(OP_LOAD_ACT, 0, 0, A0);
        emit(OP_LOAD_WGT, 0, 0, B0);
        emit(OP_GEMM,     0, 0, 0);
        emit(OP_LOAD_ACT, 0, 0, A1);
        emit(OP_LOAD_WGT, 0, 0, B1);
        emit(OP_GEMM,     1, 0, 0);
        emit(OP_STORE,    0, 0, C1);
        emit(OP_FETCH,    0, 10, PROG2);
        pw = PROG2;
        emit(OP_LOAD_ACT, 0, 0, A2);
        emit(OP_LOAD_WGT, 0, 0, B2);
        emit(OP_GEMM,     0, 0, 0);
        emit(OP_STORE,    0, 0, C2);
        emit(OP_HALT,     0, 0, 0);
        put_tile(A0, 0); put_tile(B0, 1); put_tile(A1, 2);
        put_tile(B1, 3); put_tile(A2, 4); put_tile(B2, 5);
    endtask

    initial begin
        for (int i = 0; i < MEM; i++) mem[i] = 0;
        repeat (3) @(negedge ACLK);
        ARESETN = 1;
        repeat (2) @(negedge ACLK);

        // ---- chained program, run several times with fresh data ----
        for (int n = 0; n < 5; n++) begin
            clear_mem();
            rand_tiles();
            build_chained();
            bursts = 0;
            run_job(PROG1, 16, 0, $sformatf("chained_%0d", n));
            check_result(C1, 0, 1, 2, 3, $sformatf("C1_%0d", n));
            check_result(C2, 4, 5, -1, 0, $sformatf("C2_%0d", n));
            check("no write past C1", mem[C1 + 16], SENT + C1 + 16);
            check("no write past C2", mem[C2 + 16], SENT + C2 + 16);
            check("C1 gap untouched", mem[C1 - 1], SENT + C1 - 1);
        end

        // ---- HALT only, and an empty (all-zero) block ----
        clear_mem(); pw = PROG_ERR; emit(OP_HALT, 0, 0, 0);
        run_job(PROG_ERR, 2, 0, "halt_only");
        mem[PROG_ERR] = 0; mem[PROG_ERR + 1] = 0;
        run_job(PROG_ERR, 2, 0, "zero_block_is_halt");

        // ---- error cases; each is followed by a good job to prove recovery ----
        // bad opcode
        clear_mem(); pw = PROG_ERR; emit(4'hF, 0, 0, 0);
        run_job(PROG_ERR, 2, 1, "bad_opcode", 0);

        // block ends without HALT/FETCH: must not run stale instructions from the previous block
        clear_mem(); rand_tiles(); build_chained();
        run_job(PROG1, 16, 0, "fill_buffer");                // buffer now full of old instructions
        pw = PROG_ERR; emit(OP_LOAD_ACT, 0, 0, A0);          // 1 instruction, no HALT
        mem[PROG_ERR + 2] = {OP_STORE, 28'b0}; mem[PROG_ERR + 3] = C1 * 4;   // beyond len: must not run
        for (int i = 0; i < 16; i++) mem[C1 + i] = SENT;
        run_job(PROG_ERR, 2, 1, "no_halt");
        check("stale STORE did not run", mem[C1], SENT);

        // bad INST_LEN: odd, zero, too big
        run_job(PROG1, 3, 1, "len_odd", 0);
        run_job(PROG1, 0, 1, "len_zero", 0);
        run_job(PROG1, ISZ + 2, 1, "len_too_big", 0);
        // upper bits set must not alias a small length
        reg_write(12'h08, PROG_ERR * 4);
        reg_write(12'h0C, 32'h0100_0002);
        reg_write(12'h00, 1);
        polls_u = 0;
        do begin reg_read(12'h04, st); polls_u++; end while (!st[1] && polls_u < 500);
        check("len upper bits error", st[2], 1);

        // bad FETCH length
        clear_mem(); pw = PROG_ERR; emit(OP_FETCH, 0, 3, PROG1);
        run_job(PROG_ERR, 2, 1, "fetch_odd", 0);
        clear_mem(); pw = PROG_ERR; emit(OP_FETCH, 0, 0, PROG1);
        run_job(PROG_ERR, 2, 1, "fetch_zero", 0);

        // AXI read error while loading a tile, then recovery
        clear_mem(); rand_tiles(); build_chained();
        fail_word = A1 + 2;
        run_job(PROG1, 16, 1, "read_error");
        check("stopped before STORE", mem[C1], SENT + C1);
        fail_word = -1;
        run_job(PROG1, 16, 0, "after_read_error");
        check_result(C1, 0, 1, 2, 3, "C1_recovered");

        // AXI write error while storing
        clear_mem(); rand_tiles(); build_chained();
        fail_word = C1 + 5;
        run_job(PROG1, 16, 1, "write_error");
        fail_word = -1;
        run_job(PROG1, 16, 0, "after_write_error");
        check_result(C2, 4, 5, -1, 0, "C2_recovered");

        // ---- REQUANT: LOAD, GEMM, REQUANT, STORE_Q, HALT ----
        for (int n = 0; n < 8; n++) begin
            clear_mem(); rand_tiles(); rand_rq();
            pw = PROG1;
            emit(OP_LOAD_ACT, 0, 0, A0);
            emit(OP_LOAD_WGT, 0, 0, B0);
            emit(OP_GEMM,     0, 0, 0);
            emit_rq(rq_rl, rq_zp, rq_sh, rq_m);
            emit(OP_STORE_Q,  0, 0, Q1);
            emit(OP_HALT,     0, 0, 0);
            put_tile(A0, 0); put_tile(B0, 1);
            run_job(PROG1, 12, 0, $sformatf("requant_%0d", n));
            model_rq(0, 1, -1, 0, rq_m, rq_sh, rq_zp, rq_rl);
            check_q(Q1, $sformatf("rq%0d", n));
            check("Q gap before", mem[Q1 - 1], SENT + Q1 - 1);
            check("Q gap after",  mem[Q1 + 4], SENT + Q1 + 4);
            check("Q tail untouched", mem[Q1 + 8], SENT + Q1 + 8);
        end

        // ---- accumulated K=8, one REQUANT (FETCH chained: block 2 stores) ----
        for (int n = 0; n < 4; n++) begin
            clear_mem(); rand_tiles(); rand_rq();
            pw = PROG1;
            emit(OP_LOAD_ACT, 0, 0, A0);
            emit(OP_LOAD_WGT, 0, 0, B0);
            emit(OP_GEMM,     0, 0, 0);
            emit(OP_LOAD_ACT, 0, 0, A1);
            emit(OP_LOAD_WGT, 0, 0, B1);
            emit(OP_GEMM,     1, 0, 0);
            emit_rq(rq_rl, rq_zp, rq_sh, rq_m);
            emit(OP_FETCH,    0, 4, PROG2);
            pw = PROG2;
            emit(OP_STORE_Q,  0, 0, Q1);
            emit(OP_HALT,     0, 0, 0);
            put_tile(A0, 0); put_tile(B0, 1); put_tile(A1, 2); put_tile(B1, 3);
            run_job(PROG1, 16, 0, $sformatf("requant_k8_%0d", n));
            model_rq(0, 1, 2, 3, rq_m, rq_sh, rq_zp, rq_rl);
            check_q(Q1, $sformatf("k8_%0d", n));
        end

        // ---- layer chaining: quantized tile is reloaded with LOAD_ACT, no repacking ----
        for (int n = 0; n < 4; n++) begin
            int e;
            clear_mem(); rand_tiles(); rand_rq();
            pw = PROG1;
            emit(OP_LOAD_ACT, 0, 0, A0);
            emit(OP_LOAD_WGT, 0, 0, B0);
            emit(OP_GEMM,     0, 0, 0);
            emit_rq(rq_rl, rq_zp, rq_sh, rq_m);
            emit(OP_STORE_Q,  0, 0, Q1);
            emit(OP_FETCH,    0, 10, PROG2);
            pw = PROG2;
            emit(OP_LOAD_ACT, 0, 0, Q1);
            emit(OP_LOAD_WGT, 0, 0, B1);
            emit(OP_GEMM,     0, 0, 0);
            emit(OP_STORE,    0, 0, C2);
            emit(OP_HALT,     0, 0, 0);
            put_tile(A0, 0); put_tile(B0, 1); put_tile(B1, 3);
            run_job(PROG1, 12, 0, $sformatf("chain_layers_%0d", n));
            model_rq(0, 1, -1, 0, rq_m, rq_sh, rq_zp, rq_rl);
            check_q(Q1, $sformatf("layer1_%0d", n));
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++) begin
                    e = 0;
                    for (int k = 0; k < 4; k++) e += QM[r*4 + k] * T[3][k*4 + c];
                    check($sformatf("layer2_%0d C[%0d][%0d]", n, r, c), mem[C2 + r*4 + c], 32'(e));
                end
        end

        // ---- the controller waits for the quantizer: a GEMM (accumulate=0 clears the PEs)
        //      right after REQUANT must not disturb the quantized tile ----
        for (int n = 0; n < 4; n++) begin
            clear_mem(); rand_tiles(); rand_rq();
            pw = PROG1;
            emit(OP_LOAD_ACT, 0, 0, A0);
            emit(OP_LOAD_WGT, 0, 0, B0);
            emit(OP_GEMM,     0, 0, 0);
            emit_rq(rq_rl, rq_zp, rq_sh, rq_m);
            emit(OP_GEMM,     0, 0, 0);
            emit(OP_STORE_Q,  0, 0, Q1);
            emit(OP_STORE,    0, 0, C1);
            emit(OP_HALT,     0, 0, 0);
            put_tile(A0, 0); put_tile(B0, 1);
            run_job(PROG1, 16, 0, $sformatf("requant_then_gemm_%0d", n));
            model_rq(0, 1, -1, 0, rq_m, rq_sh, rq_zp, rq_rl);
            check_q(Q1, $sformatf("rq_gemm%0d", n));
            check_result(C1, 0, 1, -1, 0, $sformatf("rq_gemm_raw%0d", n));
        end

        // ---- REQUANT error paths ----
        // shift 63 is outside the supported range
        // (followed by a HALT so the error cannot come from running off the block)
        clear_mem(); pw = PROG_ERR; emit_rq(0, 0, 63, 32'd1); emit(OP_HALT, 0, 0, 0);
        run_job(PROG_ERR, 4, 1, "requant_shift63", 0);
        clear_mem(); pw = PROG_ERR; emit_rq(1, 5, 62, 32'd1); emit(OP_HALT, 0, 0, 0);
        run_job(PROG_ERR, 4, 0, "requant_shift62", 0);
        clear_mem(); pw = PROG_ERR; emit_rq(0, 0, 0, 32'd1); emit(OP_HALT, 0, 0, 0);
        run_job(PROG_ERR, 4, 0, "requant_shift0", 0);
        // STORE_Q with a failing AXI write, then recovery
        clear_mem(); rand_tiles(); rand_rq();
        pw = PROG1;
        emit(OP_LOAD_ACT, 0, 0, A0);
        emit(OP_LOAD_WGT, 0, 0, B0);
        emit(OP_GEMM,     0, 0, 0);
        emit_rq(rq_rl, rq_zp, rq_sh, rq_m);
        emit(OP_STORE_Q,  0, 0, Q1);
        emit(OP_HALT,     0, 0, 0);
        put_tile(A0, 0); put_tile(B0, 1);
        fail_word = Q1 + 2;
        run_job(PROG1, 12, 1, "store_q_error");
        fail_word = -1;
        run_job(PROG1, 12, 0, "after_store_q_error");
        model_rq(0, 1, -1, 0, rq_m, rq_sh, rq_zp, rq_rl);
        check_q(Q1, "recovered");

        // softmax: two tile rows in one program (a trained one and a random one)
        $readmemh("tb/vectors/softmax/tests.hex", smv);
        clear_mem();
        put_sm(SM_S0, 0); put_sm(SM_S1, 30);
        pw = PROG1;
        emit(OP_LOAD_SM, 0, 0, SM_S0);
        emit_sm(6'(smv[1 + 0 * SM_PER_TEST + 1]), smv[1 + 0 * SM_PER_TEST]);
        emit(OP_STORE_P, 0, 0, SM_P0);
        emit(OP_LOAD_SM, 0, 0, SM_S1);
        emit_sm(6'(smv[1 + 30 * SM_PER_TEST + 1]), smv[1 + 30 * SM_PER_TEST]);
        emit(OP_STORE_P, 0, 0, SM_P1);
        emit(OP_HALT,    0, 0, 0);
        run_job(PROG1, 14, 0, "softmax");
        check_p(SM_P0, 0, "softmax row 0");
        check_p(SM_P1, 30, "softmax row 1");
        check("softmax no write past P", mem[SM_P0 + 16], SENT + SM_P0 + 16);
        clear_mem(); pw = PROG_ERR; emit_sm(63, 32'd1); emit(OP_HALT, 0, 0, 0);
        run_job(PROG_ERR, 4, 1, "softmax_shift63", 0);

        if (errors == 0) $display("PASS");
        else $fatal(1, "%0d errors", errors);
        $finish;
    end

    initial begin
        #200000000;
        $fatal(1, "global timeout");
    end
endmodule
