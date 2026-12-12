`timescale 1ps/1ps
module tb_axil_slave;
    localparam int A = 4, W = 4, I = 16, R = 16, N = A + W + I;

    logic ACLK = 0, ARESETN = 0;
    logic [11:0] S_AWADDR = '0, S_ARADDR = '0;
    logic [31:0] S_WDATA = '0, S_RDATA;
    logic [3:0]  S_WSTRB = '1;
    logic S_AWVALID = 0, S_WVALID = 0, S_BREADY = 0, S_ARVALID = 0, S_RREADY = 0;
    logic S_AWREADY, S_WREADY, S_BVALID, S_ARREADY, S_RVALID;
    logic [1:0] S_BRESP, S_RRESP;
    logic en, start, busy = 0;
    logic [31:0] write_bus [0:N-1];
    logic        write_en  [0:N-1];
    logic [31:0] read_bus  [0:R-1];

    int errors = 0, start_count = 0;
    int pulses [0:N-1];

    axil_slave dut (.*);

    always #5 ACLK = ~ACLK;

    // count high cycles to prove each strobe lasts exactly one clock
    always @(negedge ACLK) if (ARESETN) begin
        if (start) start_count++;
        for (int i = 0; i < N; i++) if (write_en[i]) pulses[i]++;
    end

    task automatic check(string name, logic [31:0] got, logic [31:0] exp);
        if (got !== exp) begin
            errors++;
            $display("FAIL %s: got %h, expected %h (t=%0t)", name, got, exp, $time);
        end
    endtask

    task automatic clear_counts();
        start_count = 0;
        for (int i = 0; i < N; i++) pulses[i] = 0;
    endtask

    // inputs change on negedge; DUT samples on posedge
    task automatic axi_write(logic [11:0] addr, logic [31:0] data, int bdelay = 0);
        @(negedge ACLK);
        S_AWADDR = addr; S_WDATA = data; S_AWVALID = 1; S_WVALID = 1;
        #1;
        check("AWREADY", S_AWREADY, 1);
        check("WREADY", S_WREADY, 1);
        @(negedge ACLK);
        S_AWVALID = 0; S_WVALID = 0;
        repeat (bdelay) begin
            check("BVALID held", S_BVALID, 1);
            @(negedge ACLK);
        end
        check("BVALID", S_BVALID, 1);
        check("BRESP", S_BRESP, 0);
        S_BREADY = 1;
        @(negedge ACLK);
        S_BREADY = 0;
        check("BVALID clear", S_BVALID, 0);
    endtask

    task automatic axi_read(logic [11:0] addr, logic [31:0] exp, int rdelay = 0);
        @(negedge ACLK);
        S_ARADDR = addr; S_ARVALID = 1;
        #1;
        check("ARREADY", S_ARREADY, 1);
        @(negedge ACLK);
        S_ARVALID = 0;
        repeat (rdelay) @(negedge ACLK);
        check("RVALID", S_RVALID, 1);
        check($sformatf("RDATA @%h", addr), S_RDATA, exp);
        check("RRESP", S_RRESP, 0);
        S_RREADY = 1;
        @(negedge ACLK);
        S_RREADY = 0;
        check("RVALID clear", S_RVALID, 0);
    endtask

    // write one buffer word and check only that strobe fired
    task automatic write_word(logic [11:0] addr, int flat);
        logic [31:0] data;
        data = $urandom;
        clear_counts();
        axi_write(addr, data);
        check("write_bus", write_bus[flat], data);
        for (int i = 0; i < N; i++) check($sformatf("pulses[%0d]", i), pulses[i], i == flat);
    endtask

    initial begin
        for (int i = 0; i < R; i++) read_bus[i] = $urandom;
        repeat (3) @(negedge ACLK);
        check("reset BVALID", S_BVALID, 0);
        check("reset RVALID", S_RVALID, 0);
        check("reset en", en, 0);
        ARESETN = 1;

        // CTRL / STATUS
        clear_counts();
        axi_write(12'h000, 32'h3);
        check("en", en, 1);
        check("start pulses", start_count, 1);
        axi_read(12'h000, 32'h1);
        busy = 1; axi_read(12'h004, 32'h1);
        busy = 0; axi_read(12'h004, 32'h0);
        axi_write(12'h000, 32'h0);
        check("en off", en, 0);

        // every writable word
        for (int i = 0; i < A; i++) write_word(12'h100 + 4*i, i);
        for (int i = 0; i < W; i++) write_word(12'h200 + 4*i, A + i);
        for (int i = 0; i < I; i++) write_word(12'h400 + 4*i, A + W + i);

        // results, including a stalled master
        for (int i = 0; i < R; i++) axi_read(12'h300 + 4*i, read_bus[i], i % 3);

        // unmapped / out of range: no side effects
        clear_counts();
        axi_write(12'h100 + 4*A, 32'hFFFF_FFFF);
        axi_write(12'h300, 32'hFFFF_FFFF);
        axi_write(12'h500, 32'hFFFF_FFFF, 3);
        for (int i = 0; i < N; i++) check("stray pulse", pulses[i], 0);
        check("stray start", start_count, 0);
        axi_read(12'h500, 32'h0);
        axi_read(12'h100, 32'h0);

        // AW without W must not be accepted
        @(negedge ACLK);
        S_AWVALID = 1;
        #1;
        check("AWREADY without W", S_AWREADY, 0);
        S_AWVALID = 0;

        if (errors == 0) $display("PASS");
        else $fatal(1, "%0d errors", errors);
        $finish;
    end

    initial begin
        #100000;
        $fatal(1, "timeout");
    end
endmodule