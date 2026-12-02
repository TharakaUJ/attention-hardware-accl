// attn_mem -- accelerator memory: NWORDS words of 16 lanes x 16 bit, one write port and two
// independent read ports (A and B, 1-cycle latency).  Every lane is its own 16-bit RAM so
// single elements can be written; the second read port is a duplicate copy of the whole
// memory that receives the same writes (the usual way to get 2R1W out of block RAM).
`include "attn_defs.vh"

module attn_mem (
    input  wire                clk,
    input  wire                we,
    input  wire [15:0]         we_lane,    // per-lane write enable (with we)
    input  wire [`ADDR_W-1:0]  waddr,
    input  wire [255:0]        wdata,
    input  wire [`ADDR_W-1:0]  raddr_a,
    output wire [255:0]        rdata_a,
    input  wire [`ADDR_W-1:0]  raddr_b,
    output wire [255:0]        rdata_b
);
    genvar l;
    generate
        for (l = 0; l < 16; l = l + 1) begin : lane
            ram_sdp #(.WIDTH(16), .DEPTH(`NWORDS), .AW(`ADDR_W)) port_a (
                .clk(clk), .we(we & we_lane[l]), .waddr(waddr), .wdata(wdata[16*l +: 16]),
                .raddr(raddr_a), .rdata(rdata_a[16*l +: 16]));
            ram_sdp #(.WIDTH(16), .DEPTH(`NWORDS), .AW(`ADDR_W)) port_b (
                .clk(clk), .we(we & we_lane[l]), .waddr(waddr), .wdata(wdata[16*l +: 16]),
                .raddr(raddr_b), .rdata(rdata_b[16*l +: 16]));
        end
    endgenerate
endmodule
