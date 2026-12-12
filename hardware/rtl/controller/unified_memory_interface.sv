`timescale 1ps/1ps

module unified_memory_interface #(
    parameter int DATA_WIDTH    = 8,
    parameter int BUS_WIDTH     = 32,
    parameter int ARRAY_HEIGHT  = 4,
    parameter int ARRAY_WIDTH   = 4,
    parameter int BUFFER_HEIGHT = ARRAY_HEIGHT,
    parameter int BUFFER_LENGTH = ARRAY_WIDTH,
    parameter int ACT_BUFFER_SIZE = BUFFER_HEIGHT * BUFFER_LENGTH * DATA_WIDTH / BUS_WIDTH,
    parameter int WGT_BUFFER_SIZE = BUFFER_HEIGHT * BUFFER_LENGTH * DATA_WIDTH / BUS_WIDTH,
    parameter int RESULT_BUFFER_SIZE = ARRAY_HEIGHT * ARRAY_WIDTH * DATA_WIDTH / BUS_WIDTH,
    parameter int INST_BUFFER_SIZE = 16,
    localparam int NUM_WORDS    = (BUFFER_HEIGHT * BUFFER_LENGTH * DATA_WIDTH) / BUS_WIDTH,
    
) (
    input logic clk,
    input logic rst_n,
    input logic en,
    input logic [BUS_WIDTH-1:0] input_bus [0:ACT_BUFFER_SIZE + WGT_BUFFER_SIZE + INST_BUFFER_SIZE - 1],
    output logic [BUS_WIDTH-1:0] output_bus [0:RESULT_BUFFER_SIZE - 1],
    input logic write_en [0:ACT_BUFFER_SIZE + WGT_BUFFER_SIZE + RESULT_BUFFER_SIZE + INST_BUFFER_SIZE - 1],

    output logic write_en_act    [0:NUM_WORDS-1];
    output logic write_en_weight [0:NUM_WORDS-1];
    output logic signed [BUS_WIDTH-1:0] act_in    [0:NUM_WORDS-1];
    output logic signed [BUS_WIDTH-1:0] weight_in [0:NUM_WORDS-1];
    output logic signed [BUS_WIDTH-1:0] result_out [0:NUM_RESULTS-1];

);

// this is just the memory map of the accelrator. Which address realted to which buffer. 
assign write_en_act = write_en[0:ACT_BUFFER_SIZE-1];
assign write_en_weight = write_en[ACT_BUFFER_SIZE:ACT_BUFFER_SIZE+WGT_BUFFER_SIZE-1];
assign act_in = input_bus[0:ACT_BUFFER_SIZE-1];
assign weight_in = input_bus[ACT_BUFFER_SIZE:ACT_BUFFER_SIZE+WGT_BUFFER_SIZE-1];
assign result_out = output_bus[0:RESULT_BUFFER_SIZE-1];

endmodule