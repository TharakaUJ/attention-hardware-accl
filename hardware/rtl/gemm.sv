`timescale 1ps/1ps

module gemm #(
    parameter int DATA_WIDTH = 8,
    parameter int ARRAY_HEIGHT = 4,
    parameter int ARRAY_WIDTH = 4
) (
    input logic clk,
    input logic rst_n,
    input logic en,
);

    logic signed [DATA_WIDTH-1:0] act_wire [0:ARRAY_HEIGHT-1];
    logic signed [DATA_WIDTH-1:0] weight_wire [0:ARRAY_WIDTH-1];
    logic signed [31:0] result_wire [0:ARRAY_HEIGHT*ARRAY_WIDTH-1];

    systolic_array #(
        .DATA_WIDTH(DATA_WIDTH),
        .ARRAY_HEIGHT(ARRAY_HEIGHT),
        .ARRAY_WIDTH(ARRAY_WIDTH)
    ) systolic_array_inst (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .act_in(act_wire),
        .weight_in(weight_wire),
        .act_valid_in(),
        .weight_valid_in(),
        .result(result_wire)
    );

    results_buffer #(
        .DATA_WIDTH(DATA_WIDTH),
        .BUFFER_HEIGHT(ARRAY_HEIGHT),
        .BUFFER_WIDTH(ARRAY_WIDTH)
    ) results_buffer_inst (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .data_in(result_wire),
        .data_out()
    );

    tile_buffer #(
        .DATA_WIDTH(DATA_WIDTH),
        .BUFFER_HEIGHT(ARRAY_HEIGHT),
        .BUFFER_WIDTH(ARRAY_WIDTH)
    ) tile_buffer_inst_act (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .read_start(),
        .write_en(),
        .data_in(),
        .data_out(act_wire),
        .read_done()
    );

    tile_buffer #(
        .DATA_WIDTH(DATA_WIDTH),
        .BUFFER_HEIGHT(ARRAY_HEIGHT),
        .BUFFER_WIDTH(ARRAY_WIDTH)
    ) tile_buffer_inst_weight (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .read_start(),
        .write_en(),
        .data_in(),
        .data_out(weight_wire),
        .read_done()
    );

endmodule