`timescale 1ps/1ps

// Combinational memory map.
// write_bus / write_en layout: [ACT][WGT][INST][SM_IN]
// read_bus layout:             [RESULT][QUANT][SM_OUT]   (in this order)
module unified_memory_interface #(
    parameter int BUS_WIDTH          = 32,
    parameter int ACT_BUFFER_SIZE    = 4,
    parameter int WGT_BUFFER_SIZE    = 4,
    parameter int INST_BUFFER_SIZE   = 16,
    parameter int RESULT_BUFFER_SIZE = 16,
    parameter int QUANT_BUFFER_SIZE  = 4,
    parameter int SM_IN_SIZE         = 64,  // softmax input (one tile row of S, int32)
    parameter int SM_OUT_SIZE        = 16,  // softmax output (P tiles, int8)
    parameter int WRITE_SIZE = ACT_BUFFER_SIZE + WGT_BUFFER_SIZE + INST_BUFFER_SIZE + SM_IN_SIZE,
    parameter int READ_SIZE  = RESULT_BUFFER_SIZE + QUANT_BUFFER_SIZE + SM_OUT_SIZE
) (
    // from / to the AXI slave
    input  logic [WRITE_SIZE-1:0][BUS_WIDTH-1:0] write_bus,
    input  logic [WRITE_SIZE-1:0] write_en,
    output logic [READ_SIZE-1:0][BUS_WIDTH-1:0] read_bus,

    // to / from the accelerator
    output logic [ACT_BUFFER_SIZE-1:0] write_en_act,
    output logic [WGT_BUFFER_SIZE-1:0] write_en_weight,
    output logic [INST_BUFFER_SIZE-1:0] write_en_inst,
    output logic [ACT_BUFFER_SIZE-1:0][BUS_WIDTH-1:0] act_in,
    output logic [WGT_BUFFER_SIZE-1:0][BUS_WIDTH-1:0] weight_in,
    output logic [INST_BUFFER_SIZE-1:0][BUS_WIDTH-1:0] inst_in,
    output logic [SM_IN_SIZE-1:0] write_en_sm,
    output logic [SM_IN_SIZE-1:0][BUS_WIDTH-1:0] sm_in,
    input  logic [RESULT_BUFFER_SIZE-1:0][BUS_WIDTH-1:0] result_out,
    input  logic [QUANT_BUFFER_SIZE-1:0][BUS_WIDTH-1:0] quant_out,
    input  logic [SM_OUT_SIZE-1:0][BUS_WIDTH-1:0] sm_out
);
    localparam int WGT_BASE    = ACT_BUFFER_SIZE;
    localparam int INST_BASE   = ACT_BUFFER_SIZE + WGT_BUFFER_SIZE;
    localparam int SM_IN_BASE  = INST_BASE + INST_BUFFER_SIZE;
    localparam int SM_OUT_BASE = RESULT_BUFFER_SIZE + QUANT_BUFFER_SIZE;

    always_comb begin
        for (int i = 0; i < ACT_BUFFER_SIZE; i++) begin
            write_en_act[i] = write_en[i];
            act_in[i]       = write_bus[i];
        end
        for (int i = 0; i < WGT_BUFFER_SIZE; i++) begin
            write_en_weight[i] = write_en[WGT_BASE + i];
            weight_in[i]       = write_bus[WGT_BASE + i];
        end
        for (int i = 0; i < INST_BUFFER_SIZE; i++) begin
            write_en_inst[i] = write_en[INST_BASE + i];
            inst_in[i]       = write_bus[INST_BASE + i];
        end
        for (int i = 0; i < SM_IN_SIZE; i++) begin
            write_en_sm[i] = write_en[SM_IN_BASE + i];
            sm_in[i]       = write_bus[SM_IN_BASE + i];
        end
        for (int i = 0; i < RESULT_BUFFER_SIZE; i++)
            read_bus[i] = result_out[i];
        for (int i = 0; i < QUANT_BUFFER_SIZE; i++)
            read_bus[RESULT_BUFFER_SIZE + i] = quant_out[i];
        for (int i = 0; i < SM_OUT_SIZE; i++)
            read_bus[SM_OUT_BASE + i] = sm_out[i];
    end
endmodule