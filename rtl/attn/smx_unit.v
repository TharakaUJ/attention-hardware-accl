// smx_unit -- row-wise softmax over 16-element rows stored one row per memory word.
//
// Scores S (signed Q4.12) are replaced in place by probabilities P (Q1.15), per row:
//   m = max(s);  d = m - s;  e = exp(-d);  P = min(e * 2^15 / sum(e), 32767)
//
// Everything is element-serial around a few shift registers, so the logic is tiny:
//   row   scores of the current row; rotates by one element per cycle
//   ebuf  exp values (filled as the exp pipeline delivers them), consumed by the divider
//   pbuf  finished probabilities, written back as one 256-bit word
// About 330 cycles per row.
`include "attn_defs.vh"

module smx_unit #(
    parameter ROM_FILE = "../rtl/attn/exp_rom.hex"
) (
    input  wire               clk,
    input  wire               resetn,
    input  wire               start,
    input  wire [`ADDR_W-1:0] base,       // word address of row 0
    input  wire [4:0]         rows,       // number of rows (1..31)
    output reg                busy,
    output reg                done,
    output wire [`ADDR_W-1:0] rd_addr,    // 1-cycle synchronous read of the current row
    input  wire [255:0]       rd_data,
    output reg                wr_en,
    output reg  [`ADDR_W-1:0] wr_addr,
    output reg  [255:0]       wr_data
);
    localparam S_IDLE = 4'd0, S_READ = 4'd1, S_LOAD = 4'd2, S_MAX = 4'd3, S_EXP = 4'd4,
               S_ESUM = 4'd5, S_DIV  = 4'd6, S_DWAIT = 4'd7, S_WRITE = 4'd8, S_NEXT = 4'd9;

    reg [3:0]   state;
    reg [4:0]   r_rows, row_idx, cnt, ecnt;
    reg [`ADDR_W-1:0] r_base;
    reg [255:0] row, ebuf, pbuf;
    reg signed [15:0] mx;
    reg [19:0]  sum;

    assign rd_addr = r_base + {6'd0, row_idx};

    wire signed [15:0] cur  = row[15:0];
    wire        [15:0] gap = mx - cur;                  // exact: 0 .. 65535

    // ---- exp pipeline ------------------------------------------------------------------
    wire        e_vld;
    wire [15:0] e_val;
    smx_exp #(.ROM_FILE(ROM_FILE)) u_exp (
        .clk(clk), .resetn(resetn), .in_vld(state == S_EXP), .in_d(gap),
        .out_vld(e_vld), .out_e(e_val));

    // ---- divider -----------------------------------------------------------------------
    wire        q_done;
    wire [15:0] q_val;
    smx_div u_div (
        .clk(clk), .resetn(resetn), .start(state == S_DIV), .num(ebuf[15:0]), .den(sum),
        .done(q_done), .quo(q_val));
    wire [15:0] p_val = q_val[15] ? 16'h7fff : q_val;    // 1.0 -> 32767/32768

    always @(posedge clk) begin
        if (!resetn) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; wr_en <= 1'b0;
        end else begin
            done  <= 1'b0;
            wr_en <= 1'b0;

            // exp results arrive 3 cycles after they are issued
            if (e_vld) begin
                sum   <= sum + {4'd0, e_val};
                ebuf  <= {e_val, ebuf[255:16]};
                ecnt  <= ecnt + 5'd1;
            end

            case (state)
                S_IDLE: if (start) begin
                    r_base <= base; r_rows <= rows; row_idx <= 5'd0;
                    busy <= 1'b1; state <= S_READ;
                end
                S_READ: state <= S_LOAD;
                S_LOAD: begin
                    row <= rd_data; mx <= 16'sh8000; sum <= 20'd0; ecnt <= 5'd0; cnt <= 5'd0;
                    state <= S_MAX;
                end
                S_MAX: begin                                  // 16 cycles: running maximum
                    if (cur > mx) mx <= cur;
                    row <= {row[15:0], row[255:16]};
                    cnt <= cnt + 5'd1;
                    if (cnt == 5'd15) begin cnt <= 5'd0; state <= S_EXP; end
                end
                S_EXP: begin                                  // 16 cycles: issue d = max - s
                    row <= {row[15:0], row[255:16]};
                    cnt <= cnt + 5'd1;
                    if (cnt == 5'd15) state <= S_ESUM;
                end
                S_ESUM: if (ecnt == 5'd16) begin cnt <= 5'd0; state <= S_DIV; end
                S_DIV:  state <= S_DWAIT;
                S_DWAIT: if (q_done) begin
                    pbuf <= {p_val, pbuf[255:16]};
                    ebuf <= {16'd0, ebuf[255:16]};
                    cnt  <= cnt + 5'd1;
                    state <= (cnt == 5'd15) ? S_WRITE : S_DIV;
                end
                S_WRITE: begin
                    wr_en <= 1'b1; wr_addr <= r_base + {6'd0, row_idx}; wr_data <= pbuf;
                    state <= S_NEXT;
                end
                S_NEXT: begin
                    if (row_idx == r_rows - 5'd1) begin
                        busy <= 1'b0; done <= 1'b1; state <= S_IDLE;
                    end else begin
                        row_idx <= row_idx + 5'd1; state <= S_READ;
                    end
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
