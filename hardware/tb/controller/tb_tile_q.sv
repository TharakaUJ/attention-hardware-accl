`timescale 1ps/1ps

// One real tile of the trained attention: Q[0:4, 0:4] = REQUANT(X Wq^T) for case 0.
// The memory image (program + tiles) and the expected results come from
// model/gen_tile_test.py, so this checks the RTL bit for bit against the Python model.
//
// Run from hardware/:  make run TEST=tile_q
module tb_tile_q;
    localparam int MEM = 1024;                        // words, as in gen_tile_test.py
    localparam int PROG = 'h000, C_BASE = 'h300, Q_BASE = 'h340;
    localparam int FIRST_BLOCK = 32;                  // words of the first program block

    logic ACLK = 0, ARESETN = 0;
    always #5 ACLK = ~ACLK;

    // ---------------- DUT ----------------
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

    accelerator dut (.*);                             // default parameters (4x4, 32-word program buffer)

    // ---------------- AXI memory model (random stalls, always OKAY) ----------------
    logic [31:0] mem [0:MEM-1];
    logic [31:0] expected [0:19];                     // 16 int32 sums, then 4 int8 words

    logic stall_ar, stall_aw, stall_w, gap;
    always_ff @(posedge ACLK) {stall_ar, stall_aw, stall_w, gap} <= 4'($urandom);

    logic rd_busy = 0, r_valid = 0, aw_seen = 0, w_seen = 0, b_valid = 0;
    int   rd_word, rd_left, wr_word, wr_len, wr_cnt = 0;
    logic [31:0] wr_data [0:255];

    assign M_ARREADY = !rd_busy && !stall_ar;
    assign M_RVALID  = r_valid;
    assign M_RDATA   = mem[rd_word % MEM];
    assign M_RRESP   = 2'b00;
    assign M_RLAST   = rd_left == 1;
    assign M_AWREADY = !aw_seen && !stall_aw && !b_valid;
    assign M_WREADY  = !w_seen && !stall_w && !b_valid;
    assign M_BVALID  = b_valid;
    assign M_BRESP   = 2'b00;

    always @(posedge ACLK) if (ARESETN) begin
        // read: one burst at a time, beats with random gaps
        if (M_ARVALID && M_ARREADY) begin
            rd_busy <= 1; rd_word <= M_ARADDR >> 2; rd_left <= M_ARLEN + 1;
        end
        if (rd_busy && !r_valid && !gap) r_valid <= 1;
        if (r_valid && M_RREADY) begin
            r_valid <= 0; rd_word <= rd_word + 1; rd_left <= rd_left - 1;
            if (rd_left == 1) rd_busy <= 0;
        end
        // write: collect the burst, commit it to mem, then respond
        if (M_AWVALID && M_AWREADY) begin
            aw_seen <= 1; wr_word <= M_AWADDR >> 2; wr_len <= M_AWLEN + 1;
        end
        if (M_WVALID && M_WREADY) begin
            wr_data[wr_cnt] <= M_WDATA;
            wr_cnt <= wr_cnt + 1;
            if (M_WLAST) w_seen <= 1;
        end
        if (aw_seen && w_seen && !b_valid && !gap) begin
            for (int i = 0; i < wr_len; i++) mem[(wr_word + i) % MEM] = wr_data[i];
            b_valid <= 1;
        end
        if (b_valid && M_BREADY) begin
            b_valid <= 0; aw_seen <= 0; w_seen <= 0; wr_cnt <= 0;
        end
    end

    // ---------------- AXI-Lite host ----------------
    task automatic reg_write(logic [11:0] addr, logic [31:0] data);
        @(negedge ACLK);
        S_AWADDR = addr; S_WDATA = data; S_AWVALID = 1; S_WVALID = 1;
        @(negedge ACLK);
        S_AWVALID = 0; S_WVALID = 0;
        while (!S_BVALID) @(negedge ACLK);
        if (S_BRESP != 2'b00) $fatal(1, "write to %h refused", addr);
        S_BREADY = 1;
        @(negedge ACLK);
        S_BREADY = 0;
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

    // ---------------- test ----------------
    int errors = 0;
    logic [31:0] st;
    int polls = 0;
    longint t_start;

    initial begin
        $readmemh("tb/vectors/tile_q/mem.hex", mem);
        $readmemh("tb/vectors/tile_q/expected.hex", expected);

        repeat (3) @(negedge ACLK);
        ARESETN = 1;
        repeat (2) @(negedge ACLK);

        // same three register writes the Nios will do: program address, length, start
        reg_write(12'h08, PROG * 4);
        reg_write(12'h0C, FIRST_BLOCK);
        t_start = $time;
        reg_write(12'h00, 1);
        do begin
            reg_read(12'h04, st);
            polls++;
        end while (!st[1] && polls < 5000);
        if (polls >= 5000) $fatal(1, "timeout");
        if (st[2]) $fatal(1, "accelerator reported an error (status %b)", st[2:0]);
        $display("job done in about %0d cycles", ($time - t_start) / 10);

        for (int i = 0; i < 16; i++)
            if (mem[C_BASE + i] !== expected[i]) begin
                errors++;
                $display("FAIL acc C[%0d][%0d]: got %0d, expected %0d",
                         i / 4, i % 4, $signed(mem[C_BASE + i]), $signed(expected[i]));
            end
        for (int r = 0; r < 4; r++)
            if (mem[Q_BASE + r] !== expected[16 + r]) begin
                errors++;
                $display("FAIL Q row %0d: got %h, expected %h", r, mem[Q_BASE + r], expected[16 + r]);
            end

        if (errors == 0) $display("PASS");
        else             $display("FAILED with %0d errors", errors);
        $finish;
    end
endmodule
