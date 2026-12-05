`timescale 1ps/1ps

module tile_buffer #(
    parameter int DATA_WIDTH = 8,
    parameter int BUFFER_HEIGHT = 16,
    parameter int BUFFER_LENGTH = 16
)(
    input logic clk,
    input logic rst_n,
    input logic en,
    input logic write_en [0: BUFFER_HEIGHT*BUFFER_LENGTH-1],
    input logic [DATA_WIDTH-1:0] data_in [0:BUFFER_HEIGHT*BUFFER_LENGTH-1],
    output logic [DATA_WIDTH-1:0] data_out [0:BUFFER_HEIGHT-1]
    
);

    reg [DATA_WIDTH-1:0] buffer [0:BUFFER_HEIGHT*BUFFER_LENGTH-1];
    logic [$clog2(BUFFER_LENGTH+BUFFER_HEIGHT-1):0] len_ptr;

    assign len_ptr = 0;

    always_ff @(posedge clk) begin :
        if (!rst_n) begin
            for (int i = 0; i < BUFFER_HEIGHT*BUFFER_LENGTH; i++) begin
                buffer[i] <= '0;
            end
        end else begin
            for (int i = 0; i < BUFFER_HEIGHT*BUFFER_LENGTH; i++) begin
                if (write_en[i]) begin
                    buffer[i] <= data_in[i];
                end
            end
        end
    end
    

    always_ff @(posedge clk) begin :
        if (!rst_n) begin
            for (int i = 0; i < BUFFER_HEIGHT; i++) begin
                data_out[i] <= '0;
            end
            len_ptr <= 0;
        end else if (en) begin

            for (int i = 0; i < BUFFER_HEIGHT; i++) begin
                if (len_ptr < i) begin
                    data_out[i] <= '0;
                end else if(len_ptr > i+BUFFER_LENGTH) begin
                    data_out[i] <= '0;
                end else begin
                    data_out[i] <= buffer[(len_ptr-i)*BUFFER_HEIGHT+i];
                end
            end
            len_ptr <= len_ptr + 1;
        end
    end

endmodule