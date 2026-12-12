`timescale 1ps/1ps

module unified_memory_interface #(
    parameter int BUS_WIDTH          = 32,
    parameter int ACT_BUFFER_SIZE    = 4,
    parameter int WGT_BUFFER_SIZE    = 4,
    parameter int INST_BUFFER_SIZE   = 16,
    parameter int RESULT_BUFFER_SIZE = 16,
    localparam int WRITE_SIZE = ACT_BUFFER_SIZE + WGT_BUFFER_SIZE + INST_BUFFER_SIZE
) (
    input  logic [BUS_WIDTH-1:0] write_bus [0:WRITE_SIZE-1],
    input  logic                 write_en  [0:WRITE_SIZE-1],
    output logic [BUS_WIDTH-1:0] read_bus  [0:RESULT_BUFFER_SIZE-1],

    output logic                        write_en_act    [0:ACT_BUFFER_SIZE-1],
    output logic                        write_en_weight [0:WGT_BUFFER_SIZE-1],
    output logic                        write_en_inst   [0:INST_BUFFER_SIZE-1],
    output logic signed [BUS_WIDTH-1:0] act_in          [0:ACT_BUFFER_SIZE-1],
    output logic signed [BUS_WIDTH-1:0] weight_in       [0:WGT_BUFFER_SIZE-1],
    output logic        [BUS_WIDTH-1:0] inst_in         [0:INST_BUFFER_SIZE-1],
    input  logic signed [BUS_WIDTH-1:0] result_out      [0:RESULT_BUFFER_SIZE-1]
);
    localparam int WGT_BASE  = ACT_BUFFER_SIZE;
    localparam int INST_BASE = ACT_BUFFER_SIZE + WGT_BUFFER_SIZE;

    for (genvar i = 0; i < ACT_BUFFER_SIZE; i++) begin : g_act
        assign write_en_act[i] = write_en[i];
        assign act_in[i]       = write_bus[i];
    end
    for (genvar i = 0; i < WGT_BUFFER_SIZE; i++) begin : g_wgt
        assign write_en_weight[i] = write_en[WGT_BASE + i];
        assign weight_in[i]       = write_bus[WGT_BASE + i];
    end
    for (genvar i = 0; i < INST_BUFFER_SIZE; i++) begin : g_inst
        assign write_en_inst[i] = write_en[INST_BASE + i];
        assign inst_in[i]       = write_bus[INST_BASE + i];
    end
    for (genvar i = 0; i < RESULT_BUFFER_SIZE; i++) begin : g_res
        assign read_bus[i] = result_out[i];
    end
endmodule