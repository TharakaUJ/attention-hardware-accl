`timescale 1ps/1ps

// Top level: AXI4-Lite control port, AXI4 master to system memory.
//   host  -> INST_ADDR, INST_LEN, START
//   accel -> fetches the program, runs it, raises done (error on failure)
module accelerator #(
    parameter int DATA_WIDTH      = 8,
    parameter int ARRAY_SIZE      = 4,
    parameter int INST_BUFFER_SIZE = 32,  // words, 2 per instruction
    parameter int MAX_BURST       = 16,
    parameter int QUANT_LANES     = 4,
    parameter int SM_COLS         = 16,   // softmax row length (sequence length)
    parameter int S_ADDR_WIDTH    = 12,
    parameter int M_ADDR_WIDTH    = 32
) (
    input  logic ACLK,
    input  logic ARESETN,

    // AXI4-Lite slave
    input  logic [S_ADDR_WIDTH-1:0] S_AWADDR,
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
    input  logic                    S_ARVALID,
    output logic                    S_ARREADY,
    output logic [31:0]             S_RDATA,
    output logic [1:0]              S_RRESP,
    output logic                    S_RVALID,
    input  logic                    S_RREADY,

    // AXI4 master
    output logic [M_ADDR_WIDTH-1:0] M_AWADDR,
    output logic [7:0]              M_AWLEN,
    output logic [2:0]              M_AWSIZE,
    output logic [1:0]              M_AWBURST,
    output logic                    M_AWVALID,
    input  logic                    M_AWREADY,
    output logic [31:0]             M_WDATA,
    output logic [3:0]              M_WSTRB,
    output logic                    M_WLAST,
    output logic                    M_WVALID,
    input  logic                    M_WREADY,
    input  logic [1:0]              M_BRESP,
    input  logic                    M_BVALID,
    output logic                    M_BREADY,
    output logic [M_ADDR_WIDTH-1:0] M_ARADDR,
    output logic [7:0]              M_ARLEN,
    output logic [2:0]              M_ARSIZE,
    output logic [1:0]              M_ARBURST,
    output logic                    M_ARVALID,
    input  logic                    M_ARREADY,
    input  logic [31:0]             M_RDATA,
    input  logic [1:0]              M_RRESP,
    input  logic                    M_RLAST,
    input  logic                    M_RVALID,
    output logic                    M_RREADY
);
    localparam int BUS_WIDTH          = 32;
    localparam int ACT_BUFFER_SIZE    = ARRAY_SIZE * ARRAY_SIZE * DATA_WIDTH / BUS_WIDTH;
    localparam int WGT_BUFFER_SIZE    = ACT_BUFFER_SIZE;
    localparam int RESULT_BUFFER_SIZE = ARRAY_SIZE * ARRAY_SIZE;
    localparam int QUANT_BUFFER_SIZE  = ARRAY_SIZE * ARRAY_SIZE * 8 / BUS_WIDTH;
    // softmax rows per SOFTMAX: a whole tile row when a row of S spans several tiles,
    // one row when it fits in one tile (its 16 words are then contiguous)
    localparam int SM_ROWS            = (SM_COLS == ARRAY_SIZE) ? 1 : ARRAY_SIZE;
    localparam int SM_IN_SIZE         = SM_ROWS * SM_COLS;                  // int32 S
    localparam int SM_OUT_SIZE        = SM_ROWS * SM_COLS * 8 / BUS_WIDTH;  // int8 P
    localparam int READ_SIZE          = RESULT_BUFFER_SIZE + QUANT_BUFFER_SIZE + SM_OUT_SIZE;
    localparam int WRITE_SIZE         = ACT_BUFFER_SIZE + WGT_BUFFER_SIZE + INST_BUFFER_SIZE +
                                        SM_IN_SIZE;
    localparam int INST_ADDR_W        = $clog2(INST_BUFFER_SIZE);

    wire clk   = ACLK;
    wire rst_n = ARESETN;

    // slave <-> controller
    logic        start, busy, done, error;
    logic [31:0] inst_addr, inst_len;

    // controller <-> master
    logic        cmd_valid, cmd_ready, cmd_write, cmd_done, cmd_error;
    logic [31:0] cmd_addr;
    logic [15:0] cmd_index, cmd_words;

    // master <-> memory interface
    logic [WRITE_SIZE-1:0][BUS_WIDTH-1:0]         write_bus;
    logic [WRITE_SIZE-1:0]                        write_en;
    logic [READ_SIZE-1:0][BUS_WIDTH-1:0] read_bus;
    logic [RESULT_BUFFER_SIZE-1:0][BUS_WIDTH-1:0] result_out;
    logic [QUANT_BUFFER_SIZE-1:0][BUS_WIDTH-1:0]  quant_out;
    logic [SM_OUT_SIZE-1:0][BUS_WIDTH-1:0]        sm_out;

    // memory interface <-> buffers
    logic [ACT_BUFFER_SIZE-1:0]                  write_en_act;
    logic [WGT_BUFFER_SIZE-1:0]                  write_en_weight;
    logic [INST_BUFFER_SIZE-1:0]                 write_en_inst;
    logic [ACT_BUFFER_SIZE-1:0][BUS_WIDTH-1:0]   act_in;
    logic [WGT_BUFFER_SIZE-1:0][BUS_WIDTH-1:0]   weight_in;
    logic [INST_BUFFER_SIZE-1:0][BUS_WIDTH-1:0]  inst_in;
    logic [SM_IN_SIZE-1:0]                       write_en_sm;
    logic [SM_IN_SIZE-1:0][BUS_WIDTH-1:0]        sm_in;

    // controller <-> instruction buffer / gemm
    logic [INST_ADDR_W-1:0] rd_addr;
    logic [31:0]            inst_word0, inst_word1;
    logic                   gemm_start, gemm_accumulate, gemm_busy;

    // controller <-> quantizer
    logic        quant_start, quant_busy, quant_relu;
    logic [31:0] quant_multiplier;
    logic [5:0]  quant_shift;
    logic [7:0]  quant_zero_point;

    // controller <-> softmax
    logic        sm_start, sm_busy;
    logic [31:0] sm_multiplier;
    logic [5:0]  sm_shift;

    axi4_lite_slave #(.ADDR_WIDTH(S_ADDR_WIDTH)) u_axil (
        .ACLK,
        .ARESETN,
        .S_AWADDR,
        .S_AWVALID,
        .S_AWREADY,
        .S_WDATA,
        .S_WSTRB,
        .S_WVALID,
        .S_WREADY,
        .S_BRESP,
        .S_BVALID,
        .S_BREADY,
        .S_ARADDR,
        .S_ARVALID,
        .S_ARREADY,
        .S_RDATA,
        .S_RRESP,
        .S_RVALID,
        .S_RREADY,
        .start,
        .inst_addr,
        .inst_len,
        .busy,
        .done,
        .error
    );

    controller #(
        .ACT_BUFFER_SIZE(ACT_BUFFER_SIZE),
        .WGT_BUFFER_SIZE(WGT_BUFFER_SIZE),
        .INST_BUFFER_SIZE(INST_BUFFER_SIZE),
        .RESULT_BUFFER_SIZE(RESULT_BUFFER_SIZE),
        .QUANT_BUFFER_SIZE(QUANT_BUFFER_SIZE),
        .SM_IN_SIZE(SM_IN_SIZE),
        .SM_OUT_SIZE(SM_OUT_SIZE)
    ) u_ctrl (
        .clk,
        .rst_n,
        .start,
        .inst_addr,
        .inst_len,
        .busy,
        .done,
        .error,
        .rd_addr,
        .inst_word0,
        .inst_word1,
        .cmd_valid,
        .cmd_ready,
        .cmd_write,
        .cmd_addr,
        .cmd_index,
        .cmd_words,
        .cmd_done,
        .cmd_error,
        .gemm_start,
        .gemm_accumulate,
        .gemm_busy,
        .quant_start,
        .quant_busy,
        .quant_multiplier,
        .quant_shift,
        .quant_zero_point,
        .quant_relu,
        .sm_start,
        .sm_busy,
        .sm_multiplier,
        .sm_shift
    );

    axi4_master #(
        .ADDR_WIDTH(M_ADDR_WIDTH),
        .WRITE_SIZE(WRITE_SIZE),
        .READ_SIZE(READ_SIZE),
        .MAX_BURST(MAX_BURST)
    ) u_axim (
        .ACLK, .ARESETN,
        .cmd_valid, .cmd_ready, .cmd_write, .cmd_addr, .cmd_index, .cmd_words,
        .cmd_done, .cmd_error,
        .write_bus, .write_en, .read_bus,
        .M_AWADDR, .M_AWLEN, .M_AWSIZE, .M_AWBURST, .M_AWVALID, .M_AWREADY,
        .M_WDATA, .M_WSTRB, .M_WLAST, .M_WVALID, .M_WREADY,
        .M_BRESP, .M_BVALID, .M_BREADY,
        .M_ARADDR, .M_ARLEN, .M_ARSIZE, .M_ARBURST, .M_ARVALID, .M_ARREADY,
        .M_RDATA, .M_RRESP, .M_RLAST, .M_RVALID, .M_RREADY
    );

    unified_memory_interface #(
        .BUS_WIDTH(BUS_WIDTH),
        .ACT_BUFFER_SIZE(ACT_BUFFER_SIZE),
        .WGT_BUFFER_SIZE(WGT_BUFFER_SIZE),
        .INST_BUFFER_SIZE(INST_BUFFER_SIZE),
        .RESULT_BUFFER_SIZE(RESULT_BUFFER_SIZE),
        .QUANT_BUFFER_SIZE(QUANT_BUFFER_SIZE),
        .SM_IN_SIZE(SM_IN_SIZE),
        .SM_OUT_SIZE(SM_OUT_SIZE)
    ) u_mem_if (
        .write_bus, .write_en, .read_bus,
        .write_en_act, .write_en_weight, .write_en_inst, .write_en_sm,
        .act_in, .weight_in, .inst_in, .sm_in, .result_out, .quant_out, .sm_out
    );

    instruction_buffer #(.BUS_WIDTH(BUS_WIDTH), .SIZE(INST_BUFFER_SIZE)) u_inst (
        .clk, .rst_n,
        .write_en(write_en_inst), .data_in(inst_in),
        .rd_addr, .rd_data0(inst_word0), .rd_data1(inst_word1)
    );

    gemm #(
        .DATA_WIDTH(DATA_WIDTH),
        .BUS_WIDTH(BUS_WIDTH),
        .ARRAY_HEIGHT(ARRAY_SIZE),
        .ARRAY_WIDTH(ARRAY_SIZE)
    ) u_gemm (
        .clk, .rst_n,
        .en(1'b1),
        .start(gemm_start),
        .accumulate(gemm_accumulate),
        .write_en_act, .write_en_weight, .act_in, .weight_in,
        .result_out,
        .busy(gemm_busy)
    );

    quantizer #(
        .ARRAY_SIZE(ARRAY_SIZE),
        .LANES(QUANT_LANES)
    ) u_quant (
        .clk, .rst_n,
        .start(quant_start),
        .multiplier(quant_multiplier),
        .shift(quant_shift),
        .zero_point(quant_zero_point),
        .relu(quant_relu),
        .acc_in(result_out),
        .busy(quant_busy),
        .q_out(quant_out)
    );

    softmax #(
        .T(ARRAY_SIZE),
        .ROWS(SM_ROWS),
        .COLS(SM_COLS)
    ) u_sm (
        .clk, .rst_n,
        .write_en(write_en_sm),
        .data_in(sm_in),
        .start(sm_start),
        .multiplier(sm_multiplier),
        .shift(sm_shift),
        .busy(sm_busy),
        .p_out(sm_out)
    );
endmodule
