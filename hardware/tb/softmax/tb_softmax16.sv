`timescale 1ps/1ps

// tb_softmax for a 16 x 16 array: one row of 16 per SOFTMAX
module tb_softmax16;
    tb_softmax #(.T(16), .ROWS(1)) u_tb ();
endmodule
