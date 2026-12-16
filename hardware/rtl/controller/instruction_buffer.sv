`timescale 1ps/1ps

// Holds the program. One write strobe per word, like the tile buffers.
// Reset clears it to zero, and opcode 0 is HALT, so an empty buffer halts.
//
// The read port returns two consecutive words (word0, word1 of an instruction)
// combinationally, so the controller can decode in a single cycle.
module instruction_buffer #(
    parameter int BUS_WIDTH = 32,
    parameter int SIZE      = 16,                 // words, at least 2
    localparam int ADDR_W   = $clog2(SIZE)
) (
    input  logic clk,
    input  logic rst_n,

    input  logic [SIZE-1:0]                write_en,
    input  logic [SIZE-1:0][BUS_WIDTH-1:0] data_in,

    input  logic [ADDR_W-1:0]  rd_addr,
    output logic [BUS_WIDTH-1:0] rd_data0,       // word rd_addr
    output logic [BUS_WIDTH-1:0] rd_data1        // word rd_addr + 1 (0 past the end)
);
    logic [SIZE-1:0][BUS_WIDTH-1:0] mem;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mem <= '0;
        end else begin
            for (int i = 0; i < SIZE; i++)
                if (write_en[i]) mem[i] <= data_in[i];
        end
    end

    always_comb begin
        rd_data0 = mem[rd_addr];
        rd_data1 = (int'(rd_addr) + 1 < SIZE) ? mem[int'(rd_addr) + 1] : '0;
    end
endmodule
