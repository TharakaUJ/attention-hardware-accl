`timescale 1ps/1ps

module gemm #(
    parameter int DATA_WIDTH = 8,
    parameter int BUS_WIDTH = 32,
    parameter int ARRAY_HEIGHT = 4,
    parameter int ARRAY_WIDTH = 4,
    parameter int BUFFER_HEIGHT = ARRAY_HEIGHT,
    parameter int BUFFER_LENGTH = ARRAY_WIDTH,
    localparam int NUM_WORDS = (BUFFER_HEIGHT * BUFFER_LENGTH * DATA_WIDTH) / BUS_WIDTH
) (
    input logic clk,
    input logic rst_n,
    input logic en,
    input logic start,
    input logic write_en_act [0:BUFFER_HEIGHT*BUFFER_LENGTH-1],
    input logic write_en_weight [0:BUFFER_HEIGHT*BUFFER_LENGTH-1],
    input logic signed [BUS_WIDTH-1:0] act_in [0:NUM_WORDS-1],
    input logic signed [BUS_WIDTH-1:0] weight_in [0:NUM_WORDS-1],
    output logic signed [BUS_WIDTH-1:0] result_out [0:ARRAY_HEIGHT*ARRAY_WIDTH-1],
    output logic busy
);

    initial begin
        if ((BUFFER_HEIGHT * BUFFER_LENGTH * DATA_WIDTH) % BUS_WIDTH != 0)
            $fatal(1, "BUFFER_HEIGHT*BUFFER_LENGTH*DATA_WIDTH must be a multiple of BUS_WIDTH");
    end

    logic signed [DATA_WIDTH-1:0] act_wire [0:ARRAY_HEIGHT-1];
    logic signed [DATA_WIDTH-1:0] weight_wire [0:ARRAY_WIDTH-1];
    logic signed [BUS_WIDTH-1:0] result_wire [0:ARRAY_HEIGHT*ARRAY_WIDTH-1];
    logic act_valid_wire [0:ARRAY_HEIGHT-1];
    logic weight_valid_wire [0:ARRAY_WIDTH-1];
    logic start_systolic;
    logic read_done_act;
    logic read_done_weight;
    logic accept;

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
        .result(result_wire),
        .clear(accept)
    );

    results_buffer #(
        .DATA_WIDTH(32),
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
        .BUS_WIDTH(BUS_WIDTH),
        .BUFFER_HEIGHT(BUFFER_HEIGHT),
        .BUFFER_LENGTH(BUFFER_LENGTH)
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
        .BUS_WIDTH(BUS_WIDTH),
        .BUFFER_HEIGHT(BUFFER_HEIGHT),
        .BUFFER_LENGTH(BUFFER_LENGTH)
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


    localparam int LAST_CYCLE = 3 * ARRAY_HEIGHT;
    logic [$clog2(LAST_CYCLE+1)-1:0] cycle_cnt;

    assign accept = en && start && !busy;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < ARRAY_HEIGHT; i++) act_valid_wire[i] <= 1'b0;
            for (int j = 0; j < ARRAY_WIDTH; j++) weight_valid_wire[j] <= 1'b0;
            busy <= 1'b0;
            start_systolic <= 1'b0;
            cycle_cnt <= '0;
        end else if (en) begin
            start_systolic <= accept;

            if (start_systolic) begin
                for (int i = 0; i < ARRAY_HEIGHT; i++) act_valid_wire[i] <= 1'b1;
                for (int j = 0; j < ARRAY_WIDTH; j++) weight_valid_wire[j] <= 1'b1;
            end else if (read_done_act && read_done_weight) begin
                for (int i = 0; i < ARRAY_HEIGHT; i++) act_valid_wire[i] <= 1'b0;
                for (int j = 0; j < ARRAY_WIDTH; j++) weight_valid_wire[j] <= 1'b0;
            end

            if (accept) begin
                busy <= 1'b1;
                cycle_cnt <= '0;
            end else if (busy) begin
                if (cycle_cnt == LAST_CYCLE) busy <= 1'b0;
                else cycle_cnt <= cycle_cnt + 1'b1;
            end
        end
    end
endmodule