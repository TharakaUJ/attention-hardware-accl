// attn_accel -- single-head attention accelerator:  O = softmax(Q K^T / sqrt(64)) V
//
//   Q = X Wq^T, K = X Wk^T, V = X Wv^T   X: 16 tokens x 64 features, W: 64 x 64   (Q4.12)
//
// A memory-mapped peripheral: software loads X and the weights into the memory window,
// writes CTRL.start, waits for STATUS.finished and reads O back (see attn_bus.v).
// Datapath: one 16-lane matrix engine (mm_engine) does all five matrix products and a
// small serial unit (smx_unit) does the softmax; attn_ctrl sequences them.  The memory
// ports belong to the CPU while idle and to the active compute unit while busy.
`include "attn_defs.vh"

module attn_accel #(
    parameter ROM_FILE = "../rtl/attn/exp_rom.hex"
) (
    input  wire        clk,
    input  wire        resetn,
    // slave port (PicoRV32 native handshake)
    input  wire        bus_valid,
    output wire        bus_ready,
    input  wire [16:0] bus_addr,
    input  wire [31:0] bus_wdata,
    input  wire [3:0]  bus_wstrb,
    output wire [31:0] bus_rdata,
    // status for LEDs
    output wire        busy,
    output wire        finished
);
    // ---- controller and compute units ---------------------------------------------------
    wire        start, use_smx;
    wire [31:0] cycles;
    wire        mm_start, mm_done, smx_start, smx_done;
    /* verilator lint_off UNUSED */
    wire        mm_busy, smx_busy;           // the controller tracks the run itself
    /* verilator lint_on UNUSED */
    wire [`ADDR_W-1:0] mm_a, mm_b, mm_c, mm_a_addr, mm_b_addr, mm_wr_addr;
    wire [6:0]  mm_rows, mm_cols;
    wire [2:0]  mm_ksh, mm_csh;
    wire [4:0]  mm_shift;
    wire        mm_wr_en;
    wire [3:0]  mm_wr_lane;
    wire signed [15:0] mm_wr_data;
    wire [`ADDR_W-1:0] smx_rd_addr, smx_wr_addr;
    wire        smx_wr_en;
    wire [255:0] smx_wr_data;

    attn_ctrl ctrl (
        .clk(clk), .resetn(resetn), .start(start), .busy(busy), .finished(finished),
        .cycles(cycles),
        .mm_start(mm_start), .mm_a(mm_a), .mm_b(mm_b), .mm_c(mm_c), .mm_rows(mm_rows),
        .mm_cols(mm_cols), .mm_ksh(mm_ksh), .mm_csh(mm_csh), .mm_shift(mm_shift),
        .mm_done(mm_done), .smx_start(smx_start), .smx_done(smx_done), .use_smx(use_smx));

    // ---- memory with three possible masters ---------------------------------------------
    wire [255:0] rdata_a, rdata_b;
    wire         bus_mem_we;
    wire [15:0]  bus_mem_lane;
    wire [`ADDR_W-1:0] bus_mem_waddr, bus_mem_raddr;
    wire [255:0] bus_mem_wdata;

    wire         mem_we    = !busy ? bus_mem_we    : use_smx ? smx_wr_en : mm_wr_en;
    wire [15:0]  mem_lane  = !busy ? bus_mem_lane  : use_smx ? 16'hffff  : (16'd1 << mm_wr_lane);
    wire [`ADDR_W-1:0] mem_waddr = !busy ? bus_mem_waddr : use_smx ? smx_wr_addr : mm_wr_addr;
    wire [255:0] mem_wdata = !busy ? bus_mem_wdata : use_smx ? smx_wr_data : {16{mm_wr_data}};
    wire [`ADDR_W-1:0] raddr_a = !busy ? bus_mem_raddr : use_smx ? smx_rd_addr : mm_a_addr;

    attn_mem mem (
        .clk(clk), .we(mem_we), .we_lane(mem_lane), .waddr(mem_waddr), .wdata(mem_wdata),
        .raddr_a(raddr_a), .rdata_a(rdata_a), .raddr_b(mm_b_addr), .rdata_b(rdata_b));

    mm_engine engine (
        .clk(clk), .resetn(resetn), .start(mm_start), .base_a(mm_a), .base_b(mm_b),
        .base_c(mm_c), .rows(mm_rows), .cols(mm_cols), .ksh(mm_ksh), .csh(mm_csh),
        .shift(mm_shift), .busy(mm_busy), .done(mm_done),
        .a_addr(mm_a_addr), .b_addr(mm_b_addr), .a_data(rdata_a), .b_data(rdata_b),
        .wr_en(mm_wr_en), .wr_addr(mm_wr_addr), .wr_lane(mm_wr_lane), .wr_data(mm_wr_data));

    smx_unit #(.ROM_FILE(ROM_FILE)) softmax (
        .clk(clk), .resetn(resetn), .start(smx_start), .base(`W_S), .rows(5'd16),
        .busy(smx_busy), .done(smx_done), .rd_addr(smx_rd_addr), .rd_data(rdata_a),
        .wr_en(smx_wr_en), .wr_addr(smx_wr_addr), .wr_data(smx_wr_data));

    // ---- CPU side -----------------------------------------------------------------------
    attn_bus bus (
        .clk(clk), .resetn(resetn), .valid(bus_valid), .ready(bus_ready), .addr(bus_addr),
        .wdata(bus_wdata), .wstrb(bus_wstrb), .rdata(bus_rdata),
        .ctl_start(start), .ctl_busy(busy), .ctl_finished(finished), .ctl_cycles(cycles),
        .mem_we(bus_mem_we), .mem_we_lane(bus_mem_lane), .mem_waddr(bus_mem_waddr),
        .mem_wdata(bus_mem_wdata), .mem_raddr(bus_mem_raddr), .mem_rdata(rdata_a));
endmodule
