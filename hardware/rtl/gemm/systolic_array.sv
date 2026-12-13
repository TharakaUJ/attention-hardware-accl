
module systolic_array #(
    parameter int DATA_WIDTH = 8,
    parameter int ARRAY_WIDTH = 16,
    parameter int ARRAY_HEIGHT = 16,
    parameter int BUS_WIDTH = 32
)(
    input logic clk,
    input logic rst_n,
    input logic en,
    input logic clear,

    input logic signed [DATA_WIDTH-1:0] act_in
        [0:ARRAY_HEIGHT-1],

    input logic signed [DATA_WIDTH-1:0] weight_in
        [0:ARRAY_WIDTH-1],

    input logic act_valid_in [0:ARRAY_HEIGHT-1],
    input logic weight_valid_in [0:ARRAY_WIDTH-1],

    output logic signed [BUS_WIDTH-1:0] result
        [0:ARRAY_HEIGHT*ARRAY_WIDTH-1]
);

    logic signed [DATA_WIDTH-1:0] act_bus
        [0:ARRAY_HEIGHT-1][0:ARRAY_WIDTH];

    logic signed [DATA_WIDTH-1:0] weight_bus
        [0:ARRAY_HEIGHT][0:ARRAY_WIDTH-1];

    logic act_valid_bus
        [0:ARRAY_HEIGHT-1][0:ARRAY_WIDTH];

    logic weight_valid_bus
        [0:ARRAY_HEIGHT][0:ARRAY_WIDTH-1];

    genvar i, j;

    generate
        // Activation inputs enter from the left
        for (i = 0; i < ARRAY_HEIGHT; i++) begin : ACT_IN_GEN
            assign act_bus[i][0] = act_in[i];
            assign act_valid_bus[i][0] = act_valid_in[i];
        end

        // Weight inputs enter from the top
        for (j = 0; j < ARRAY_WIDTH; j++) begin : WEIGHT_IN_GEN
            assign weight_bus[0][j] = weight_in[j];
            assign weight_valid_bus[0][j] = weight_valid_in[j];
        end

        // PE grid
        for (i = 0; i < ARRAY_HEIGHT; i++) begin : ROW
            for (j = 0; j < ARRAY_WIDTH; j++) begin : COL

                systolic_pe #(
                    .DATA_WIDTH(DATA_WIDTH),
                    .ACCUM_WIDTH(32)
                ) pe (
                    .clk(clk),
                    .rst_n(rst_n),
                    .en(en),
                    .clear(clear),

                    .act_in(act_bus[i][j]),
                    .weight_in(weight_bus[i][j]),

                    .act_valid_in(act_valid_bus[i][j]),
                    .weight_valid_in(weight_valid_bus[i][j]),

                    .act_out(act_bus[i][j+1]),
                    .weight_out(weight_bus[i+1][j]),

                    .act_valid_out(act_valid_bus[i][j+1]),
                    .weight_valid_out(weight_valid_bus[i+1][j]),

                    .psum_out(result[i*ARRAY_WIDTH+j])
                );

            end
        end
    endgenerate

endmodule
