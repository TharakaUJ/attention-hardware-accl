`timescale 1ps/1ps
// AXI4-Lite slave wrapper around `gemm`.
//
// Address decode: addr[11:8] = region (selector), addr[7:2] = word index.
//   0x000  CTRL    RW  bit0 = en, bit1 = start (write 1 -> one-cycle pulse, reads 0)
//   0x004  STATUS  RO  bit0 = busy
//   0x100 + 4*i    ACT    [i]  WO  -> write_en_act[i] pulse + act_in[i]
//   0x200 + 4*i    WEIGHT [i]  WO  -> write_en_weight[i] pulse + weight_in[i]
//   0x300 + 4*i    RESULT [i]  RO  <- result_out[i]
// Add new modules later as new regions (0x4xx, ...).
module gemm_axil_wrapper #(
    parameter int DATA_WIDTH    = 8,
    parameter int BUS_WIDTH     = 32,
    parameter int ARRAY_HEIGHT  = 4,
    parameter int ARRAY_WIDTH   = 4,
    parameter int BUFFER_HEIGHT = ARRAY_HEIGHT,
    parameter int BUFFER_LENGTH = ARRAY_WIDTH,
    parameter int ADDR_WIDTH    = 12,
    localparam int NUM_WORDS    = (BUFFER_HEIGHT * BUFFER_LENGTH * DATA_WIDTH) / BUS_WIDTH,
    localparam int NUM_RESULTS  = ARRAY_HEIGHT * ARRAY_WIDTH
) (
    input  logic                  ACLK,
    input  logic                  ARESETN,

    input  logic [ADDR_WIDTH-1:0] S_AWADDR,
    input  logic                  S_AWVALID,
    output logic                  S_AWREADY,
    input  logic [31:0]           S_WDATA,
    input  logic [3:0]            S_WSTRB,   // ignored: full-word writes only
    input  logic                  S_WVALID,
    output logic                  S_WREADY,
    output logic [1:0]            S_BRESP,
    output logic                  S_BVALID,
    input  logic                  S_BREADY,

    input  logic [ADDR_WIDTH-1:0] S_ARADDR,
    input  logic                  S_ARVALID,
    output logic                  S_ARREADY,
    output logic [31:0]           S_RDATA,
    output logic [1:0]            S_RRESP,
    output logic                  S_RVALID,
    input  logic                  S_RREADY
);
    localparam logic [3:0] R_CTRL = 4'h0, R_ACT = 4'h1, R_WGT = 4'h2, R_RES = 4'h3;

    // ---------------- GEMM signals ----------------
    logic en_r, start_r, busy;
    logic write_en_act    [0:NUM_WORDS-1];
    logic write_en_weight [0:NUM_WORDS-1];
    logic signed [BUS_WIDTH-1:0] act_in    [0:NUM_WORDS-1];
    logic signed [BUS_WIDTH-1:0] weight_in [0:NUM_WORDS-1];
    logic signed [BUS_WIDTH-1:0] result_out [0:NUM_RESULTS-1];

    gemm #(
        .DATA_WIDTH(DATA_WIDTH),
        .BUS_WIDTH(BUS_WIDTH),
        .ARRAY_HEIGHT(ARRAY_HEIGHT),
        .ARRAY_WIDTH(ARRAY_WIDTH),
        .BUFFER_HEIGHT(BUFFER_HEIGHT),
        .BUFFER_LENGTH(BUFFER_LENGTH)
    ) u_gemm (
        .clk(ACLK),
        .rst_n(ARESETN),
        .en(en_r),
        .start(start_r),
        .write_en_act(write_en_act),
        .write_en_weight(write_en_weight),
        .act_in(act_in),
        .weight_in(weight_in),
        .result_out(result_out),
        .busy(busy)
    );

    // ---------------- Write channel ----------------
    // Accept AW and W together, one write at a time.
    logic wr_fire;
    assign wr_fire   = S_AWVALID && S_WVALID && !S_BVALID;
    assign S_AWREADY = wr_fire;
    assign S_WREADY  = wr_fire;
    assign S_BRESP   = 2'b00;

    wire [3:0] wr_region = S_AWADDR[11:8];
    wire [5:0] wr_idx    = S_AWADDR[7:2];

    always_ff @(posedge ACLK or negedge ARESETN) begin
        if (!ARESETN) begin
            S_BVALID <= 1'b0;
            en_r     <= 1'b0;
            start_r  <= 1'b0;
            for (int i = 0; i < NUM_WORDS; i++) begin
                write_en_act[i]    <= 1'b0;
                write_en_weight[i] <= 1'b0;
                act_in[i]          <= '0;
                weight_in[i]       <= '0;
            end
        end else begin
            // default: pulses last one cycle
            start_r <= 1'b0;
            for (int i = 0; i < NUM_WORDS; i++) begin
                write_en_act[i]    <= 1'b0;
                write_en_weight[i] <= 1'b0;
            end

            if (S_BVALID && S_BREADY) S_BVALID <= 1'b0;

            if (wr_fire) begin
                S_BVALID <= 1'b1;
                case (wr_region)
                    R_CTRL: if (wr_idx == 0) begin
                        en_r    <= S_WDATA[0];
                        start_r <= S_WDATA[1];
                    end
                    R_ACT: if (wr_idx < NUM_WORDS) begin
                        act_in[wr_idx]       <= S_WDATA[BUS_WIDTH-1:0];
                        write_en_act[wr_idx] <= 1'b1;
                    end
                    R_WGT: if (wr_idx < NUM_WORDS) begin
                        weight_in[wr_idx]       <= S_WDATA[BUS_WIDTH-1:0];
                        write_en_weight[wr_idx] <= 1'b1;
                    end
                    default: ;
                endcase
            end
        end
    end

    // ---------------- Read channel ----------------
    wire rd_fire = S_ARVALID && !S_RVALID;
    assign S_ARREADY = rd_fire;
    assign S_RRESP   = 2'b00;

    wire [3:0] rd_region = S_ARADDR[11:8];
    wire [5:0] rd_idx    = S_ARADDR[7:2];

    always_ff @(posedge ACLK or negedge ARESETN) begin
        if (!ARESETN) begin
            S_RVALID <= 1'b0;
            S_RDATA  <= '0;
        end else begin
            if (S_RVALID && S_RREADY) S_RVALID <= 1'b0;
            if (rd_fire) begin
                S_RVALID <= 1'b1;
                S_RDATA  <= '0;
                case (rd_region)
                    R_CTRL: begin
                        if (rd_idx == 0) S_RDATA <= {30'b0, 1'b0, en_r};
                        if (rd_idx == 1) S_RDATA <= {31'b0, busy};
                    end
                    R_RES: if (rd_idx < NUM_RESULTS) S_RDATA <= result_out[rd_idx];
                    default: ;
                endcase
            end
        end
    end
endmodule