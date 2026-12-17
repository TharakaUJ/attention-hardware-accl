`timescale 1ps/1ps
// AXI4-Lite slave: control, status and address registers only.
//
//   0x00  CTRL      WO  bit0 = start (one-cycle pulse), reads 0
//   0x04  STATUS    RO  bit0 = busy, bit1 = done, bit2 = error
//   0x08  INST_ADDR RW  first instruction block in system memory (byte address)
//   0x0C  INST_LEN  RW  length of that first block in words
//
// Controller contract:
//   busy  : level, must be high from the cycle after `start` until the job ends
//   done  : one-cycle pulse at the end of a job
//   error : one-cycle pulse, at or before the end of a failed job
//
// While locked (start or busy), starts and address writes return SLVERR.
// WSTRB is ignored (full-word writes only). Address bits [1:0] are forced to 0.
module axi4_lite_slave #(
    parameter int ADDR_WIDTH = 12
) (
    input  logic                  ACLK,
    input  logic                  ARESETN,

    input  logic [ADDR_WIDTH-1:0] S_AWADDR,
    input  logic                  S_AWVALID,
    output logic                  S_AWREADY,
    input  logic [31:0]           S_WDATA,
    input  logic [3:0]            S_WSTRB,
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
    input  logic                  S_RREADY,

    // to / from the controller
    output logic                  start,
    output logic [31:0]           inst_addr,
    output logic [31:0]           inst_len,
    input  logic                  busy,
    input  logic                  done,
    input  logic                  error
);
    typedef logic [ADDR_WIDTH-3:0] word_t;
    localparam word_t W_CTRL = 0, W_STATUS = 1, W_INST_ADDR = 2, W_INST_LEN = 3;
    localparam logic [1:0] OKAY = 2'b00, SLVERR = 2'b10;

    logic done_r, error_r;
    wire  locked = start || busy;

    // ---------------- Write channel ----------------
    wire wr_fire = S_AWVALID && S_WVALID && !S_BVALID;
    assign S_AWREADY = wr_fire;
    assign S_WREADY  = wr_fire;

    word_t wr_word;
    assign wr_word   = S_AWADDR[ADDR_WIDTH-1:2];
    wire        start_req = wr_word == W_CTRL && S_WDATA[0];
    wire        addr_reg  = wr_word == W_INST_ADDR || wr_word == W_INST_LEN;
    wire        reject    = locked && (start_req || addr_reg);

    always_ff @(posedge ACLK or negedge ARESETN) begin
        if (!ARESETN) begin
            S_BVALID <= 1'b0;
            S_BRESP  <= OKAY;
            start    <= 1'b0;
            inst_addr <= '0;
            inst_len  <= '0;
            done_r   <= 1'b0;
            error_r  <= 1'b0;
        end else begin
            start <= 1'b0;
            if (done)  done_r  <= 1'b1;
            if (error) error_r <= 1'b1;
            if (S_BVALID && S_BREADY) S_BVALID <= 1'b0;

            if (wr_fire) begin
                S_BVALID <= 1'b1;
                S_BRESP  <= reject ? SLVERR : OKAY;
                if (!reject) begin
                    if (start_req) begin
                        start   <= 1'b1;
                        done_r  <= 1'b0;
                        error_r <= 1'b0;
                    end
                    if (wr_word == W_INST_ADDR) inst_addr <= {S_WDATA[31:2], 2'b00};
                    if (wr_word == W_INST_LEN)  inst_len  <= S_WDATA;
                end
            end
        end
    end

    // ---------------- Read channel ----------------
    wire rd_fire = S_ARVALID && !S_RVALID;
    assign S_ARREADY = rd_fire;
    assign S_RRESP   = OKAY;

    word_t rd_word;
    assign rd_word = S_ARADDR[ADDR_WIDTH-1:2];

    always_ff @(posedge ACLK or negedge ARESETN) begin
        if (!ARESETN) begin
            S_RVALID <= 1'b0;
            S_RDATA  <= '0;
        end else begin
            if (S_RVALID && S_RREADY) S_RVALID <= 1'b0;
            if (rd_fire) begin
                S_RVALID <= 1'b1;
                case (rd_word)
                    W_STATUS: S_RDATA <= {29'b0, error_r, done_r, locked};
                    W_INST_ADDR: S_RDATA <= inst_addr;
                    W_INST_LEN:  S_RDATA <= inst_len;
                    default:  S_RDATA <= '0;
                endcase
            end
        end
    end
endmodule