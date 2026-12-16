`timescale 1ps/1ps
module tb_axi4_lite_slave;
    logic ACLK = 0, ARESETN = 0;
    logic [11:0] S_AWADDR = '0, S_ARADDR = '0;
    logic [31:0] S_WDATA = '0, S_RDATA;
    logic [3:0]  S_WSTRB = '1;
    logic S_AWVALID = 0, S_WVALID = 0, S_BREADY = 0, S_ARVALID = 0, S_RREADY = 0;
    logic S_AWREADY, S_WREADY, S_BVALID, S_ARREADY, S_RVALID;
    logic [1:0] S_BRESP, S_RRESP;
    logic start, busy = 0, done = 0, error = 0;
    logic [31:0] act_addr, wgt_addr, res_addr;

    int errors = 0, start_count = 0;

    axi4_lite_slave dut (.*);

    always #5 ACLK = ~ACLK;

    // count high cycles to prove `start` lasts exactly one clock
    always @(negedge ACLK) if (ARESETN && start) start_count++;

    task automatic check(string name, logic [31:0] got, logic [31:0] exp);
        if (got !== exp) begin
            errors++;
            $display("FAIL %s: got %h, expected %h (t=%0t)", name, got, exp, $time);
        end
    endtask

    // inputs change on negedge; DUT samples on posedge
    task automatic axi_write(logic [11:0] addr, logic [31:0] data, int bdelay = 0,
                             logic [1:0] resp = 2'b00);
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
        check("BRESP", S_BRESP, resp);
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

    task automatic pulse_end(logic fail);
        @(negedge ACLK);
        done = 1; error = fail; busy = 0;
        @(negedge ACLK);
        done = 0; error = 0;
    endtask

    initial begin
        repeat (3) @(negedge ACLK);
        check("reset BVALID", S_BVALID, 0);
        check("reset RVALID", S_RVALID, 0);
        check("reset start", start, 0);
        ARESETN = 1;
        axi_read(12'h04, 32'h0);

        // address registers: readback, alignment, delayed handshakes
        axi_write(12'h08, 32'h1000_0000);
        axi_write(12'h0C, 32'h2000_0007, 3);
        axi_write(12'h10, 32'h3000_0010);
        axi_read(12'h08, 32'h1000_0000);
        axi_read(12'h0C, 32'h2000_0004, 2);
        axi_read(12'h10, 32'h3000_0010);
        check("act_addr", act_addr, 32'h1000_0000);
        check("wgt_addr", wgt_addr, 32'h2000_0004);
        check("res_addr", res_addr, 32'h3000_0010);

        // start a job; model the controller raising busy
        start_count = 0;
        axi_write(12'h00, 32'h1);
        busy = 1;
        check("start pulses", start_count, 1);
        axi_read(12'h04, 32'h1);

        // locked: start and address writes are rejected
        axi_write(12'h00, 32'h1, 0, 2'b10);
        axi_write(12'h08, 32'hDEAD_BEE0, 0, 2'b10);
        axi_write(12'h0C, 32'hDEAD_BEE0, 0, 2'b10);
        axi_write(12'h10, 32'hDEAD_BEE0, 0, 2'b10);
        axi_write(12'h00, 32'h0);
        check("no extra start", start_count, 1);
        check("act_addr held", act_addr, 32'h1000_0000);
        check("wgt_addr held", wgt_addr, 32'h2000_0004);
        check("res_addr held", res_addr, 32'h3000_0010);

        // done is sticky
        pulse_end(0);
        axi_read(12'h04, 32'h2);
        axi_read(12'h04, 32'h2);

        // next start clears flags; failed job sets done and error
        axi_write(12'h00, 32'h1);
        busy = 1;
        axi_read(12'h04, 32'h1);
        pulse_end(1);
        axi_read(12'h04, 32'h6);
        axi_write(12'h00, 32'h1);
        busy = 1;
        axi_read(12'h04, 32'h1);
        pulse_end(0);

        // unmapped: no side effects, no aliasing
        start_count = 0;
        axi_write(12'h100, 32'h1);
        axi_write(12'h808, 32'hFFFF_FFF0);
        check("stray start", start_count, 0);
        check("no alias", act_addr, 32'h1000_0000);
        axi_read(12'h100, 32'h0);
        axi_read(12'h00, 32'h0);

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