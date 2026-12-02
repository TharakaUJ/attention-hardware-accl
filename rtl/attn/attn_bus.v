// attn_bus -- memory-mapped slave of the accelerator (PicoRV32 native bus handshake:
// `valid` is held until `ready`).  Byte offsets inside the accelerator region:
//
//   0x00000 - 0x0ffff   memory window: the accelerator memory as a flat int16 array
//                       (element e at byte 2*e, see attn_defs.vh); only 16-/32-bit
//                       accesses are supported.  Accesses are held off (ready stays low)
//                       while a run is in progress, so software never sees half-updated data.
//   0x10000  CTRL       write bit 0 = 1: start a run (ignored while busy)
//   0x10004  STATUS     bit 0 busy, bit 1 finished (sticky until the next start)
//   0x10008  CYCLES     clock cycles used by the last run
//   0x1000c  ID         0xa77e0001
`include "attn_defs.vh"

module attn_bus (
    input  wire               clk,
    input  wire               resetn,
    input  wire               valid,
    output wire               ready,
    /* verilator lint_off UNUSED */
    input  wire [16:0]        addr,         // byte offset; bits [1:0] are not decoded
    /* verilator lint_on UNUSED */
    input  wire [31:0]        wdata,
    input  wire [3:0]         wstrb,
    output wire [31:0]        rdata,
    // controller
    output wire               ctl_start,
    input  wire               ctl_busy,
    input  wire               ctl_finished,
    input  wire [31:0]        ctl_cycles,
    // memory (used only while idle; attn_accel multiplexes it with the compute units)
    output wire               mem_we,
    output wire [15:0]        mem_we_lane,
    output wire [`ADDR_W-1:0] mem_waddr,
    output wire [255:0]       mem_wdata,
    output wire [`ADDR_W-1:0] mem_raddr,
    input  wire [255:0]       mem_rdata
);
    reg  rdy;
    wire is_csr = addr[16];
    wire in_win = (addr[15:5] < `NWORDS);
    // first cycle of a request that can be served now (CSRs always, memory only when idle)
    wire go     = valid && !rdy && (is_csr || !ctl_busy);

    always @(posedge clk) rdy <= resetn & go;
    assign ready = rdy;

    // ---- writes ------------------------------------------------------------------------
    assign ctl_start = go && is_csr && wstrb[0] && wdata[0] && (addr[3:2] == 2'd0);

    wire [15:0] sel_lo = 16'd1 << {addr[4:2], 1'b0};     // lanes of the addressed 32-bit pair
    wire [15:0] sel_hi = 16'd1 << {addr[4:2], 1'b1};
    assign mem_we      = go && !is_csr && in_win && (wstrb != 4'd0);
    assign mem_we_lane = (sel_lo & {16{wstrb[0] & wstrb[1]}}) | (sel_hi & {16{wstrb[2] & wstrb[3]}});
    assign mem_waddr   = addr[15:5];
    assign mem_wdata   = {8{wdata}};                     // every pair sees the bus word

    // ---- reads (data is returned in the cycle `ready` is high) --------------------------
    assign mem_raddr = addr[15:5];

    reg [31:0] csr_val;
    always @* begin
        case (addr[3:2])
            2'd0:    csr_val = 32'd0;
            2'd1:    csr_val = {30'd0, ctl_finished, ctl_busy};
            2'd2:    csr_val = ctl_cycles;
            default: csr_val = 32'ha77e0001;
        endcase
    end

    reg        q_csr, q_win;
    reg [2:0]  q_pair;
    reg [31:0] q_csr_val;
    always @(posedge clk) begin
        q_csr <= is_csr; q_win <= in_win; q_pair <= addr[4:2]; q_csr_val <= csr_val;
    end

    assign rdata = q_csr ? q_csr_val : (q_win ? mem_rdata[32*q_pair +: 32] : 32'd0);
endmodule
