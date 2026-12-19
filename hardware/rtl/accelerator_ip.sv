`timescale 1ps/1ps

// Platform Designer wrapper (top level named in ip/accelerator_hw.tcl).
//
// Adds the AXI signals Platform Designer expects but the accelerator does not use:
//   *PROT  : 000  (unprivileged, secure, data access); slave inputs are ignored
//   *CACHE : 0011 (normal, non-cacheable, bufferable), the usual value for a DMA master
//   *ID    : one ID (0); the master has only one transaction outstanding
module accelerator_ip #(
    parameter int DATA_WIDTH       = 8,
    parameter int ARRAY_SIZE       = 4,
    parameter int INST_BUFFER_SIZE = 32,
    parameter int MAX_BURST        = 16,
    parameter int S_ADDR_WIDTH     = 12,
    parameter int M_ADDR_WIDTH     = 32
) (
    input  logic ACLK,
    input  logic ARESETN,

    // AXI4-Lite slave
    input  logic [S_ADDR_WIDTH-1:0] S_AWADDR,
    input  logic [2:0]              S_AWPROT,
    input  logic                    S_AWVALID,
    output logic                    S_AWREADY,
    input  logic [31:0]             S_WDATA,
    input  logic [3:0]              S_WSTRB,
    input  logic                    S_WVALID,
    output logic                    S_WREADY,
    output logic [1:0]              S_BRESP,
    output logic                    S_BVALID,
    input  logic                    S_BREADY,
    input  logic [S_ADDR_WIDTH-1:0] S_ARADDR,
    input  logic [2:0]              S_ARPROT,
    input  logic                    S_ARVALID,
    output logic                    S_ARREADY,
    output logic [31:0]             S_RDATA,
    output logic [1:0]              S_RRESP,
    output logic                    S_RVALID,
    input  logic                    S_RREADY,

    // AXI4 master
    output logic [0:0]              M_AWID,
    output logic [M_ADDR_WIDTH-1:0] M_AWADDR,
    output logic [7:0]              M_AWLEN,
    output logic [2:0]              M_AWSIZE,
    output logic [1:0]              M_AWBURST,
    output logic [3:0]              M_AWCACHE,
    output logic [2:0]              M_AWPROT,
    output logic                    M_AWVALID,
    input  logic                    M_AWREADY,
    output logic [31:0]             M_WDATA,
    output logic [3:0]              M_WSTRB,
    output logic                    M_WLAST,
    output logic                    M_WVALID,
    input  logic                    M_WREADY,
    input  logic [0:0]              M_BID,
    input  logic [1:0]              M_BRESP,
    input  logic                    M_BVALID,
    output logic                    M_BREADY,
    output logic [0:0]              M_ARID,
    output logic [M_ADDR_WIDTH-1:0] M_ARADDR,
    output logic [7:0]              M_ARLEN,
    output logic [2:0]              M_ARSIZE,
    output logic [1:0]              M_ARBURST,
    output logic [3:0]              M_ARCACHE,
    output logic [2:0]              M_ARPROT,
    output logic                    M_ARVALID,
    input  logic                    M_ARREADY,
    input  logic [0:0]              M_RID,
    input  logic [31:0]             M_RDATA,
    input  logic [1:0]              M_RRESP,
    input  logic                    M_RLAST,
    input  logic                    M_RVALID,
    output logic                    M_RREADY
);
    assign M_AWID    = 1'b0;
    assign M_ARID    = 1'b0;
    assign M_AWCACHE = 4'b0011;
    assign M_ARCACHE = 4'b0011;
    assign M_AWPROT  = 3'b000;
    assign M_ARPROT  = 3'b000;

    accelerator #(
        .DATA_WIDTH(DATA_WIDTH),
        .ARRAY_SIZE(ARRAY_SIZE),
        .INST_BUFFER_SIZE(INST_BUFFER_SIZE),
        .MAX_BURST(MAX_BURST),
        .S_ADDR_WIDTH(S_ADDR_WIDTH),
        .M_ADDR_WIDTH(M_ADDR_WIDTH)
    ) u_acc (
        .ACLK, .ARESETN,
        .S_AWADDR, .S_AWVALID, .S_AWREADY, .S_WDATA, .S_WSTRB, .S_WVALID, .S_WREADY,
        .S_BRESP, .S_BVALID, .S_BREADY,
        .S_ARADDR, .S_ARVALID, .S_ARREADY, .S_RDATA, .S_RRESP, .S_RVALID, .S_RREADY,
        .M_AWADDR, .M_AWLEN, .M_AWSIZE, .M_AWBURST, .M_AWVALID, .M_AWREADY,
        .M_WDATA, .M_WSTRB, .M_WLAST, .M_WVALID, .M_WREADY,
        .M_BRESP, .M_BVALID, .M_BREADY,
        .M_ARADDR, .M_ARLEN, .M_ARSIZE, .M_ARBURST, .M_ARVALID, .M_ARREADY,
        .M_RDATA, .M_RRESP, .M_RLAST, .M_RVALID, .M_RREADY
    );
endmodule
