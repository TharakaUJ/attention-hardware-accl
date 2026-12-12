`timescale 1ps/1ps
// Self-checking testbench. Activations row-major, weights transposed
// (column-major B), 4 int8 per 32-bit word (byte 0 = lowest), result_out[i*W+j] = C[i][j].
module tb_gemm_axil;
    localparam int H = 4, W = 4, K = 4;           // K = inner dim = tile length
    localparam int NUM_WORDS = (H*K*8)/32;

    logic ACLK = 0, ARESETN = 1;   // 1 then 0 at t=1 so negedge-reset blocks trigger
    logic [11:0] AWADDR, ARADDR;
    logic AWVALID = 0, WVALID = 0, BREADY = 0, ARVALID = 0, RREADY = 0;
    logic [31:0] WDATA, RDATA;
    logic [3:0] WSTRB = 4'hF;
    logic AWREADY, WREADY, BVALID, ARREADY, RVALID;
    logic [1:0] BRESP, RRESP;

    gemm_axil_wrapper dut (
        .ACLK, .ARESETN,
        .S_AWADDR(AWADDR), .S_AWVALID(AWVALID), .S_AWREADY(AWREADY),
        .S_WDATA(WDATA), .S_WSTRB(WSTRB), .S_WVALID(WVALID), .S_WREADY(WREADY),
        .S_BRESP(BRESP), .S_BVALID(BVALID), .S_BREADY(BREADY),
        .S_ARADDR(ARADDR), .S_ARVALID(ARVALID), .S_ARREADY(ARREADY),
        .S_RDATA(RDATA), .S_RRESP(RRESP), .S_RVALID(RVALID), .S_RREADY(RREADY)
    );

    always #5000 ACLK = ~ACLK;   // 100 MHz (timescale is ps)

    int errors = 0;

    task automatic axi_write(input [11:0] addr, input [31:0] data);
        @(posedge ACLK); #1;
        AWADDR = addr; AWVALID = 1; WDATA = data; WVALID = 1; BREADY = 1;
        do @(posedge ACLK); while (!(AWREADY && WREADY));
        #1; AWVALID = 0; WVALID = 0;
        do @(posedge ACLK); while (!BVALID);
        #1; BREADY = 0;
        if (BRESP !== 2'b00) begin $error("BRESP=%0b", BRESP); errors++; end
    endtask

    task automatic axi_read(input [11:0] addr, output [31:0] data);
        @(posedge ACLK); #1;
        ARADDR = addr; ARVALID = 1; RREADY = 1;
        do @(posedge ACLK); while (!ARREADY);
        #1; ARVALID = 0;
        do @(posedge ACLK); while (!RVALID);
        data = RDATA;
        #1; RREADY = 0;
    endtask

    function automatic [31:0] pack4(input byte a, b, c, d);
        return {d, c, b, a};
    endfunction

    // Matrices live at module level (iverilog can't pass unpacked arrays to tasks)
    byte A [0:H-1][0:K-1];
    byte B [0:K-1][0:W-1];
    byte flatA [0:H*K-1];
    byte flatW [0:K*W-1];
    int  C [0:H-1][0:W-1];

    // Load A, B, run, and compare against golden C = A*B.
    // tile_buffer streams buffer row r into array row/col r, so PE(i,j) computes
    //   sum_k actbuf[i*K+k] * wbuf[j*K+k]
    // => activations are row-major, weights must be stored TRANSPOSED:
    //   wbuf[j*K+k] = B[k][j]   (i.e. column-major B)
    task automatic run_gemm(input string name);
        logic [31:0] r;
        int timeout;
        for (int i = 0; i < H; i++) for (int k = 0; k < K; k++) flatA[i*K+k] = A[i][k];
        for (int k = 0; k < K; k++) for (int j = 0; j < W; j++) flatW[j*K+k] = B[k][j];
        for (int w = 0; w < NUM_WORDS; w++) begin
            axi_write(12'h100 + 4*w, pack4(flatA[4*w], flatA[4*w+1], flatA[4*w+2], flatA[4*w+3]));
            axi_write(12'h200 + 4*w, pack4(flatW[4*w], flatW[4*w+1], flatW[4*w+2], flatW[4*w+3]));
        end
        axi_write(12'h000, 32'h3);                 // en=1, start=1
        repeat (4) @(posedge ACLK);
        timeout = 0;
        r = 32'h1;
        while (r[0] && timeout < 200) begin
            axi_read(12'h004, r);
            timeout = timeout + 1;
        end
        if (r[0]) begin $error("%s: busy timeout", name); errors++; end
        repeat (8) @(posedge ACLK);

        for (int i = 0; i < H; i++) for (int j = 0; j < W; j++) begin
            C[i][j] = 0;
            for (int k = 0; k < K; k++) C[i][j] += int'(A[i][k]) * int'(B[k][j]);
        end
        for (int i = 0; i < H; i++) for (int j = 0; j < W; j++) begin
            axi_read(12'h300 + 4*(i*W+j), r);
            if ($signed(r) !== C[i][j]) begin
                $error("%s: C[%0d][%0d] got %0d expected %0d", name, i, j, $signed(r), C[i][j]);
                errors++;
            end
        end
        $display("[%0t] %s done", $time, name);
    endtask

    logic [31:0] rd;

    initial begin
        $dumpfile("./build/tb_gemm_axil_slave.vcd");
        $dumpvars(0, tb_gemm_axil);
        #1 ARESETN = 0;                // real falling edge for async resets
        repeat (5) @(posedge ACLK);
        ARESETN = 1;
        repeat (3) @(posedge ACLK);

        // Test 1: AXI register sanity (layout independent)
        axi_read(12'h000, rd);  if (rd !== 0) begin $error("CTRL reset value %h", rd); errors++; end
        axi_write(12'h000, 32'h1);
        axi_read(12'h000, rd);  if (rd !== 1) begin $error("CTRL readback %h", rd); errors++; end
        axi_read(12'h004, rd);  if (rd !== 0) begin $error("STATUS should be idle %h", rd); errors++; end

        // Test 2: identity * B  ->  C must equal B (checks weight/result mapping)
        for (int i = 0; i < H; i++) for (int k = 0; k < K; k++) A[i][k] = (i == k);
        for (int k = 0; k < K; k++) for (int j = 0; j < W; j++) B[k][j] = k*W + j + 1;
        run_gemm("identity");

        // Test 3: random signed int8
        repeat (3) begin
            for (int i = 0; i < H; i++) for (int k = 0; k < K; k++) A[i][k] = $urandom_range(0,255) - 128;
            for (int k = 0; k < K; k++) for (int j = 0; j < W; j++) B[k][j] = $urandom_range(0,255) - 128;
            run_gemm("random");
        end

        if (errors == 0) $display("PASS: all tests passed");
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end

    initial begin #50_000_000; $error("global timeout"); $finish; end
endmodule