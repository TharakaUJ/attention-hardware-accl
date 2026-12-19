`timescale 1ns/1ps

// tb_tile_buffer on a 16 x 16 tile (4 bus words per tile row)
module tb_tile_buffer16;
    tb_tile_buffer #(.HEIGHT(16), .LENGTH(16)) u_tb ();
endmodule
