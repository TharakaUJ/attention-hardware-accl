
`timescale 1ns/1ps

module tile_buffer #(
    parameter int DATA_WIDTH = 8,
    parameter int BUS_WIDTH = 32,
    parameter int BUFFER_HEIGHT = 16,
    parameter int BUFFER_LENGTH = 16,
    parameter bit TRANSPOSE = 0   // 1: store the transpose of the input tile (square only)
)(
    input logic clk,
    input logic rst_n,

    input logic en,

    input logic read_start,

    input logic [BUFFER_HEIGHT*BUFFER_LENGTH*DATA_WIDTH/BUS_WIDTH-1:0] write_en,
    input logic [BUFFER_HEIGHT*BUFFER_LENGTH*DATA_WIDTH/BUS_WIDTH-1:0][BUS_WIDTH-1:0] data_in,

    output logic [BUFFER_HEIGHT-1:0][DATA_WIDTH-1:0] data_out,

    output logic read_done
);

    localparam int TOTAL_CYCLES = BUFFER_LENGTH + BUFFER_HEIGHT - 1;

    localparam int PTR_WIDTH = (TOTAL_CYCLES <= 1) ? 1 : $clog2(TOTAL_CYCLES);

    // The input is the tile row by row: word i holds row i / WPR, elements
    // (i % WPR) * EPW + j for j = 0 .. EPW-1 (element j in bits [j*DATA_WIDTH +: DATA_WIDTH]).
    localparam int EPW = BUS_WIDTH / DATA_WIDTH;        // elements per word
    localparam int WPR = BUFFER_LENGTH / EPW;           // words per tile row

    logic [DATA_WIDTH-1:0] buffer [0:BUFFER_HEIGHT*BUFFER_LENGTH-1];

    logic [PTR_WIDTH-1:0] len_ptr;
    logic reading;

    logic [BUS_WIDTH-1:0] word;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < BUFFER_HEIGHT*BUFFER_LENGTH; i++) begin
                buffer[i] <= '0;
            end
        end else begin
            for (int i = 0; i < BUFFER_HEIGHT*BUFFER_LENGTH*DATA_WIDTH/BUS_WIDTH; i++) begin
                word = data_in[i];   // single select first: Icarus rejects data_in[i][...]
                if (write_en[i]) begin
                    for (int j = 0; j < BUS_WIDTH/DATA_WIDTH; j++) begin
                        // element (row i / WPR, col (i % WPR) * EPW + j); TRANSPOSE swaps them
                        buffer[TRANSPOSE ? ((i % WPR) * EPW + j) * BUFFER_LENGTH + i / WPR
                                         : i * EPW + j] <= word[j*DATA_WIDTH +: DATA_WIDTH];
                    end
                end
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            len_ptr  <= '0;
            reading  <= 1'b0;
            read_done <= 1'b0;

            for (int i = 0; i < BUFFER_HEIGHT; i++) begin
                data_out[i] <= '0;
            end

        end else begin

            if (en) read_done <= 1'b0;

            if (read_start) begin
                len_ptr <= '0;
                reading <= 1'b1;

                for (int i = 0; i < BUFFER_HEIGHT; i++) begin
                    data_out[i] <= '0;
                end

            end else if (en && reading) begin

                for (int i = 0; i < BUFFER_HEIGHT; i++) begin

                    if ((len_ptr >= i) && (len_ptr < i + BUFFER_LENGTH)) begin
                        data_out[i] <= buffer[i * BUFFER_LENGTH + (len_ptr - i)];
                    end else begin
                        data_out[i] <= '0;
                    end

                end

                if (len_ptr == TOTAL_CYCLES - 1) begin
                    reading  <= 1'b0;
                    read_done <= 1'b1;
                end else begin
                    len_ptr <= len_ptr + 1'b1;
                end

            end
        end
    end

endmodule
