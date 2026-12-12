`timescale 1ps/1ps

module accelator # (

) (
    // axi4-lite slave interface


    // axi4 master interface

);

axi4_lite_slave #(
    .DATA_WIDTH(DATA_WIDTH),
    .BUS_WIDTH(BUS_WIDTH),
    .ARRAY_HEIGHT(ARRAY_HEIGHT),
    .ARRAY_WIDTH(ARRAY_WIDTH),
    .BUFFER_HEIGHT(BUFFER_HEIGHT),
    .BUFFER_LENGTH(BUFFER_LENGTH)
) u_axil (
    .ACLK(clk),
    .ARESETN(rst_n),

    .S_AWADDR(S_AWADDR),
    .S_AWVALID(S_AWVALID),
    .S_AWREADY(S_AWREADY),
    .S_WDATA(S_WDATA),
    .S_WSTRB(S_WSTRB),   // ignored: full-word writes only
    .S_WVALID(S_WVALID),
    .S_WREADY(S_WREADY),
    .S_BRESP(S_BRESP),
    .S_BVALID(S_BVALID),
    .S_BREADY(S_BREADY),

    .S_ARADDR(S_ARADDR),
    .S_ARVALID(S_ARVALID),
    .S_ARREADY(S_ARREADY),
    .S_RDATA(S_RDATA),
    .S_RRESP(S_RRESP),
    .S_RVALID(S_RVALID),
    .S_RREADY(S_RREADY)
);

unified_memory_interface #(
    .DATA_WIDTH(DATA_WIDTH),
    .BUS_WIDTH(BUS_WIDTH),
    .ARRAY_HEIGHT(ARRAY_HEIGHT),
    .ARRAY_WIDTH(ARRAY_WIDTH),
    .BUFFER_HEIGHT(BUFFER_HEIGHT),
    .BUFFER_LENGTH(BUFFER_LENGTH)
) u_mem_if (
    .clk(clk),
    .rst_n(rst_n),
    .en(en),
    .input_bus(input_bus),
    .output_bus(output_bus),
    .write_en(write_en),

    .write_en_act(write_en_act),
    .write_en_weight(write_en_weight),
    .act_in(act_in),
    .weight_in(weight_in),
    .result_out(result_out)
);

gemm #(
    .DATA_WIDTH(DATA_WIDTH),
    .BUS_WIDTH(BUS_WIDTH),
    .ARRAY_HEIGHT(ARRAY_HEIGHT),
    .ARRAY_WIDTH(ARRAY_WIDTH),
    .BUFFER_HEIGHT(BUFFER_HEIGHT),
    .BUFFER_LENGTH(BUFFER_LENGTH)
) u_gemm (
    .clk(clk),
    .rst_n(rst_n),
    .en(en),
    .start(start),
    .write_en_act(write_en_act),
    .write_en_weight(write_en_weight),
    .act_in(act_in),
    .weight_in(weight_in),
    .result_out(result_out)
);

endmodule