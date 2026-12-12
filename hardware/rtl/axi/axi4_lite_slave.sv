`timescale 1ps/1ps
// Standalone AXI4-Lite slave. Connect to unified_memory_interface / gemm one level up.
//
// Address decode: addr[11:8] = region, addr[7:2] = word index.
//   0x000  CTRL    RW  bit0 = en, bit1 = start (write 1 -> one-cycle pulse, reads 0)
//   0x004  STATUS  RO  bit0 = busy
//   0x100 + 4*i    ACT    [i]  WO
//   0x200 + 4*i    WEIGHT [i]  WO
//   0x300 + 4*i    RESULT [i]  RO
//   0x400 + 4*i    INST   [i]  WO
module axil_slave #(
    parameter int BUS_WIDTH          = 32,
    parameter int ACT_BUFFER_SIZE    = 4,
    parameter int WGT_BUFFER_SIZE    = 4,
    parameter int INST_BUFFER_SIZE   = 16,
    parameter int RESULT_BUFFER_SIZE = 16,
    parameter int ADDR_WIDTH         = 12,
    localparam int WRITE_SIZE = ACT_BUFFER_SIZE + WGT_BUFFER_SIZE + INST_BUFFER_SIZE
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
    input  logic                  S_RREADY,

    // user side
    output logic                  en,
    output logic                  start,
    input  logic                  busy,
    output logic [BUS_WIDTH-1:0]  write_bus [0:WRITE_SIZE-1],
    output logic                  write_en  [0:WRITE_SIZE-1],
    input  logic [BUS_WIDTH-1:0]  read_bus  [0:RESULT_BUFFER_SIZE-1]
);
    localparam logic [3:0] R_CTRL = 4'h0, R_ACT = 4'h1, R_WGT = 4'h2,
                           R_RES = 4'h3, R_INST = 4'h4;
    localparam int ACT_BASE  = 0;
    localparam int WGT_BASE  = ACT_BUFFER_SIZE;
    localparam int INST_BASE = ACT_BUFFER_SIZE + WGT_BUFFER_SIZE;

    // ---------------- Write channel ----------------
    // Accept AW and W together, one write at a time.
    logic wr_fire;
    assign wr_fire   = S_AWVALID && S_WVALID && !S_BVALID;
    assign S_AWREADY = wr_fire;
    assign S_WREADY  = wr_fire;
    assign S_BRESP   = 2'b00;

    wire [3:0] wr_region = S_AWADDR[11:8];
    wire [5:0] wr_idx    = S_AWADDR[7:2];

    // AXI address -> flat buffer index
    logic wr_hit;
    int   wr_flat;
    always_comb begin
        wr_hit  = 1'b0;
        wr_flat = 0;
        case (wr_region)
            R_ACT:  begin wr_hit = wr_idx < ACT_BUFFER_SIZE;        wr_flat = ACT_BASE  + wr_idx; end
            R_WGT:  begin wr_hit = wr_idx < WGT_BUFFER_SIZE;        wr_flat = WGT_BASE  + wr_idx; end
            R_INST: begin wr_hit = wr_idx < INST_BUFFER_SIZE; wr_flat = INST_BASE + wr_idx; end
            default: ;
        endcase
    end

    always_ff @(posedge ACLK or negedge ARESETN) begin
        if (!ARESETN) begin
            S_BVALID <= 1'b0;
            en     <= 1'b0;
            start  <= 1'b0;
            for (int i = 0; i < WRITE_SIZE; i++) begin
                write_en[i]  <= 1'b0;
                write_bus[i] <= '0;
            end
        end else begin
            // default: pulses last one cycle
            start <= 1'b0;
            for (int i = 0; i < WRITE_SIZE; i++) write_en[i] <= 1'b0;

            if (S_BVALID && S_BREADY) S_BVALID <= 1'b0;

            if (wr_fire) begin
                S_BVALID <= 1'b1;
                if (wr_region == R_CTRL && wr_idx == 0) begin
                    en    <= S_WDATA[0];
                    start <= S_WDATA[1];
                end
                if (wr_hit) begin
                    write_bus[wr_flat] <= S_WDATA[BUS_WIDTH-1:0];
                    write_en[wr_flat]  <= 1'b1;
                end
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
                        if (rd_idx == 0) S_RDATA <= {31'b0, en};
                        if (rd_idx == 1) S_RDATA <= {31'b0, busy};
                    end
                    R_RES: if (rd_idx < RESULT_BUFFER_SIZE) S_RDATA <= read_bus[rd_idx];
                    default: ;
                endcase
            end
        end
    end
endmodule