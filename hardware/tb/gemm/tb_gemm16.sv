`timescale 1ps/1ps

// tb_gemm on a 16 x 16 array (4 bus words per tile row)
module tb_gemm16;
    tb_gemm #(.N(16)) u_tb ();
endmodule
