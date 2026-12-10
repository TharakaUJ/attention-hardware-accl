`timescale 1ps/1ps

module results_buffer #(
    parameter int DATA_WIDTH = 32,
    parameter int BUFFER_HEIGHT = 16,
    parameter int BUFFER_WIDTH = 16
)(
    input logic clk,
    input logic rst_n,
    input logic en,
    input logic signed [DATA_WIDTH-1:0] data_in [0:BUFFER_HEIGHT*BUFFER_WIDTH-1],
    output logic signed [DATA_WIDTH-1:0] data_out [0:BUFFER_HEIGHT*BUFFER_WIDTH-1]

);


always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        for (int i = 0; i < BUFFER_HEIGHT*BUFFER_WIDTH; i++) begin
            data_out[i] <= '0;
        end
    end else if (en) begin
        for (int i = 0; i < BUFFER_HEIGHT*BUFFER_WIDTH; i++) begin
            data_out[i] <= data_in[i];
        end
    end
end


endmodule
