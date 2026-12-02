// ram_sdp -- simple dual-port RAM: one write port, one read port, synchronous read.
// Written in the plain inference style so Quartus maps it onto M9K block RAM.
// "no_rw_check": the design never reads and writes the same address in the same cycle,
// so Quartus does not need to add read-during-write bypass logic.
module ram_sdp #(
    parameter WIDTH = 16,
    parameter DEPTH = 1104,
    parameter AW    = 11
) (
    input  wire             clk,
    input  wire             we,
    input  wire [AW-1:0]    waddr,
    input  wire [WIDTH-1:0] wdata,
    input  wire [AW-1:0]    raddr,
    output reg  [WIDTH-1:0] rdata
);
    (* ramstyle = "M9K, no_rw_check" *) reg [WIDTH-1:0] mem [0:DEPTH-1];

    integer i;
    initial for (i = 0; i < DEPTH; i = i + 1) mem[i] = {WIDTH{1'b0}};

    always @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        rdata <= mem[raddr];
    end
endmodule
