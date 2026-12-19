`timescale 1ps/1ps
module tb_axi4_master;
    localparam int WS = 24, RS = 16, MB = 4, MEM = 4096;

    logic ACLK = 0, ARESETN = 0;
    always #5 ACLK = ~ACLK;

    logic cmd_valid = 0, cmd_ready, cmd_write = 0, cmd_done, cmd_error;
    logic [31:0] cmd_addr = '0;
    logic [15:0] cmd_index = '0, cmd_words = '0;
    logic [WS-1:0][31:0] write_bus;
    logic [WS-1:0] write_en;
    logic [RS-1:0][31:0] read_bus;
    logic [31:0] M_AWADDR, M_WDATA, M_ARADDR, M_RDATA;
    logic [7:0]  M_AWLEN, M_ARLEN;
    logic [2:0]  M_AWSIZE, M_ARSIZE;
    logic [1:0]  M_AWBURST, M_ARBURST, M_BRESP, M_RRESP;
    logic [3:0]  M_WSTRB;
    logic M_AWVALID, M_AWREADY, M_WLAST, M_WVALID, M_WREADY, M_BVALID, M_BREADY;
    logic M_ARVALID, M_ARREADY, M_RLAST, M_RVALID, M_RREADY;

    axi4_master #(.MAX_BURST(MB)) dut (.*);

    int errors = 0;
    task automatic check(string name, logic [31:0] got, logic [31:0] exp);
        if (got !== exp) begin
            errors++;
            $display("FAIL %s: got %h, expected %h (t=%0t)", name, got, exp, $time);
        end
    endtask

    // ---------------- memory model with random stalls ----------------
    logic [31:0] mem [0:MEM-1];
    logic [WS-1:0][31:0] buffer;
    int   strobes = 0, bursts = 0, fail_word = -1;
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

    task automatic check_burst(logic [31:0] a, logic [7:0] l,
                                        logic [2:0] s, logic [1:0] b);
        check("size", s, 2);
        check("burst type", b, 1);
        check("max burst", int'(l) < MB, 1);
        check("4KB boundary", (int'(a[11:0]) + (int'(l) + 1) * 4) <= 4096, 1);
    endtask

    always @(posedge ACLK) if (ARESETN) begin
        // read side
        if (M_ARVALID && M_ARREADY) begin
            check_burst(M_ARADDR, M_ARLEN, M_ARSIZE, M_ARBURST);
            rd_busy <= 1;
            rd_word <= M_ARADDR >> 2;
            rd_left <= M_ARLEN + 1;
            bursts++;
        end
        if (rd_busy && !r_valid && !gap) r_valid <= 1;
        if (r_valid && M_RREADY) begin
            r_valid <= 0;
            rd_word <= rd_word + 1;
            rd_left <= rd_left - 1;
            if (rd_left == 1) rd_busy <= 0;
        end

        // write side: AW and W may arrive in either order
        if (M_AWVALID && M_AWREADY) begin
            check_burst(M_AWADDR, M_AWLEN, M_AWSIZE, M_AWBURST);
            aw_seen <= 1;
            wr_word <= M_AWADDR >> 2;
            wr_len  <= M_AWLEN + 1;
            bursts++;
        end
        if (M_WVALID && M_WREADY) begin
            check("WSTRB", M_WSTRB, 4'hF);
            wr_data[wr_cnt] <= M_WDATA;
            wr_cnt <= wr_cnt + 1;
            if (M_WLAST) w_seen <= 1;
        end
        if (aw_seen && w_seen && !b_valid && !gap) begin
            check("beat count", wr_cnt, wr_len);
            wr_bad = 0;
            for (int i = 0; i < wr_len; i++) begin
                if (wr_word + i == fail_word) wr_bad = 1;
                mem[(wr_word + i) % MEM] = wr_data[i];
            end
            b_valid <= 1;
        end
        if (b_valid && M_BREADY) begin
            b_valid <= 0;
            aw_seen <= 0;
            w_seen  <= 0;
            wr_cnt  <= 0;
        end

        // unified memory side
        for (int i = 0; i < WS; i++) if (write_en[i]) begin
            buffer[i] = write_bus[i];
            strobes++;
        end
    end

    // VALID and its payload must hold until READY
    logic ar_wait = 0, aw_wait = 0, w_wait = 0;
    logic [39:0] ar_prev, aw_prev;
    logic [32:0] w_prev;
    always @(posedge ACLK) if (ARESETN) begin
        if (ar_wait) check("AR stable", M_ARVALID && {M_ARADDR, M_ARLEN} == ar_prev, 1);
        if (aw_wait) check("AW stable", M_AWVALID && {M_AWADDR, M_AWLEN} == aw_prev, 1);
        if (w_wait)  check("W stable",  M_WVALID  && {M_WDATA, M_WLAST} == w_prev, 1);
        ar_wait <= M_ARVALID && !M_ARREADY;
        aw_wait <= M_AWVALID && !M_AWREADY;
        w_wait  <= M_WVALID  && !M_WREADY;
        ar_prev <= {M_ARADDR, M_ARLEN};
        aw_prev <= {M_AWADDR, M_AWLEN};
        w_prev  <= {M_WDATA, M_WLAST};
    end

    // result words, registered like the accelerator output
    logic [31:0] seed = 32'hA500_0000;
    always_ff @(posedge ACLK)
        for (int i = 0; i < RS; i++) read_bus[i] <= seed + i;

    // ---------------- tests ----------------
    task automatic command(logic wr, logic [31:0] a, int idx, int n, logic exp_err);
        @(negedge ACLK);
        check("cmd_ready", cmd_ready, 1);
        strobes = 0; bursts = 0;
        cmd_write = wr; cmd_addr = a; cmd_index = 16'(idx); cmd_words = 16'(n);
        cmd_valid = 1;
        @(negedge ACLK);
        cmd_valid = 0;
        while (!cmd_done) @(negedge ACLK);
        check("cmd_error", cmd_error, exp_err);
        @(negedge ACLK);
        check("done is one cycle", cmd_done, 0);
    endtask

    task automatic load(logic [31:0] a, int idx, int n);
        command(0, a, idx, n, 0);
        check("strobes", strobes, n);
        for (int i = 0; i < n; i++) check("loaded", buffer[idx+i], mem[(a >> 2) + i]);
    endtask

    task automatic store(logic [31:0] a, int idx, int n);
        command(1, a, idx, n, 0);
        for (int i = 0; i < n; i++) check("stored", mem[(a >> 2) + i], seed + idx + i);
        check("no write past end", mem[(a >> 2) + n], init_val((a >> 2) + n));
    endtask

    function automatic logic [31:0] init_val(int i);
        return 32'h1234_0000 + i;
    endfunction

    initial begin
        for (int i = 0; i < MEM; i++) mem[i] = init_val(i);
        repeat (3) @(negedge ACLK);
        ARESETN = 1;

        repeat (20) begin                    // repeat to vary stall patterns
            load(32'h0100, 0, 4);
            load(32'h0200, 4, 4);
            load(32'h0300, 0, 24);           // several bursts
            load(32'h0FF8, 2, 6);            // crosses 4 KB
            check("4KB split bursts", bursts, 2);
        end

        store(32'h1000, 0, 16);
        store(32'h1FF4, 3, 7);               // crosses 4 KB
        store(32'h2100, 15, 1);

        command(0, 32'h0100, 0, 0, 0);       // empty
        check("no traffic", bursts, 0);
        command(0, 32'h0100, 20, 5, 1);      // past end of write_bus
        command(1, 32'h0100, 10, 7, 1);      // past end of read_bus
        check("no traffic", bursts, 0);

        fail_word = (32'h0400 >> 2) + 1;     // read error on beat 1
        command(0, 32'h0400, 0, 12, 1);
        check("strobes before error", strobes, 1);
        check("stops after bad burst", bursts, 1);

        fail_word = (32'h2400 >> 2) + 5;     // write error in burst 2
        command(1, 32'h2400, 0, 16, 1);
        check("stops after bad burst", bursts, 2);

        fail_word = -1;
        load(32'h0100, 0, 8);                // recovers
        store(32'h3000, 0, 16);

        if (errors == 0) $display("PASS");
        else $fatal(1, "%0d errors", errors);
        $finish;
    end

    initial begin
        #1000000;
        $fatal(1, "timeout");
    end
endmodule