`timescale 1ps/1ps

module gemm #(
    parameter int DATA_WIDTH = 8,
    parameter int ARRAY_HEIGHT = 4,
    parameter int ARRAY_WIDTH = 4
) (
    input logic clk,
    input logic rst_n,
    input logic en,
    input logic start,
    input logic write_en_act [0:ARRAY_HEIGHT*ARRAY_WIDTH-1],
    input logic write_en_weight [0:ARRAY_HEIGHT*ARRAY_WIDTH-1],
    input logic [DATA_WIDTH-1:0] act_in [0:ARRAY_HEIGHT*ARRAY_WIDTH-1],
    input logic [DATA_WIDTH-1:0] weight_in [0:ARRAY_HEIGHT*ARRAY_WIDTH-1],
    output logic [31:0] result_out [0:ARRAY_HEIGHT*ARRAY_WIDTH-1],
    output logic busy
);

    logic signed [DATA_WIDTH-1:0] act_wire [0:ARRAY_HEIGHT-1];
    logic signed [DATA_WIDTH-1:0] weight_wire [0:ARRAY_WIDTH-1];
    logic signed [31:0] result_wire [0:ARRAY_HEIGHT*ARRAY_WIDTH-1];
    logic act_valid_wire [0:ARRAY_HEIGHT-1];
    logic weight_valid_wire [0:ARRAY_WIDTH-1];
    logic start_systolic;
    logic read_done_act;
    logic read_done_weight;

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
        .act_valid_in(act_valid_wire),
        .weight_valid_in(weight_valid_wire),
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
        .data_out(result_out)
    );

    tile_buffer #(
        .DATA_WIDTH(DATA_WIDTH),
        .BUFFER_HEIGHT(ARRAY_HEIGHT),
        .BUFFER_LENGTH(ARRAY_WIDTH)
    ) tile_buffer_inst_act (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .read_start(start_systolic),
        .write_en(write_en_act),
        .data_in(act_in),
        .data_out(act_wire),
        .read_done(read_done_act)
    );

    tile_buffer #(
        .DATA_WIDTH(DATA_WIDTH),
        .BUFFER_HEIGHT(ARRAY_HEIGHT),
        .BUFFER_LENGTH(ARRAY_WIDTH)
    ) tile_buffer_inst_weight (
        .clk(clk),
        .rst_n(rst_n),
        .en(en),
        .read_start(start_systolic),
        .write_en(write_en_weight),
        .data_in(weight_in),
        .data_out(weight_wire),
        .read_done(read_done_weight)
    );

    // systolic array controller
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < ARRAY_HEIGHT; i++) begin
                act_valid_wire[i] <= 1'b0;
            end
            for (int j = 0; j < ARRAY_WIDTH; j++) begin
                weight_valid_wire[j] <= 1'b0;
            end
            busy <= 1'b0;
            start_systolic <= 1'b0;
        end else if (en) begin
            if (start) begin
                for (int i = 0; i < ARRAY_HEIGHT; i++) begin
                    act_valid_wire[i] <= 1'b1;
                end
                for (int j = 0; j < ARRAY_WIDTH; j++) begin
                    weight_valid_wire[j] <= 1'b1;
                end
                busy <= 1'b1;
                start_systolic <= 1'b1;
            end else if (read_done_act && read_done_weight) begin
                for (int i = 0; i < ARRAY_HEIGHT; i++) begin
                    act_valid_wire[i] <= 1'b0;
                end
                for (int j = 0; j < ARRAY_WIDTH; j++) begin
                    weight_valid_wire[j] <= 1'b0;
                end
                busy <= 1'b0;
                start_systolic <= 1'b0;
            end else begin
                start_systolic <= 1'b0;
            end
        end
    end


endmodule