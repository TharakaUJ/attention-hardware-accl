`timescale 1ps/1ps

// Softmax unit: ROWS rows of S (COLS int32 each) -> P (int8 0..127).
//
// Golden model: softmax_fixed() in model/attn_int8.py, per row:
//   y = max(S) - S                                    (>= 0, < 2^32)
//   t = (y * multiplier + 2^(shift-1)) >> shift       (t = y * c * log2(e), 8 fraction bits)
//   e = n < 16 ? EXP_TABLE[t & 255] >> n : 0          (n = t >> 8; table in Q15)
//   r = (127 << 24) / sum(e)                          (one division per row)
//   P = (e * r + 2^23) >> 24
// Sizes: e <= 2^15, sum <= COLS * 2^15, and sum >= 2^15 (the maximum gives e = 2^15),
// so r < 2^16 and e * r < 2^31.
//
// Layouts: what the GEMM side uses for T x T tiles (STORE: int32 tiles, LOAD_ACT: int8
// tiles), the tiles of the rows one after another:
//   input   int32 word  (col / T) * T * T + row * T + col % T
//   output  int8 byte   (col / T) * T * T + row * T + col % T   (4 bytes per word)
// Two shapes fit in one contiguous piece of memory:
//   ROWS == T   whole tile rows, COLS / T tiles (T = 4: 4 rows of 16)
//   COLS == T   ROWS rows inside one tile       (T = 16: 1 row of 16)
//
// Interface (same handshake as the quantizer):
//   - write_en / data_in fill the input buffer (from the unified memory interface).
//   - start is a 1-cycle pulse; busy is high the cycle after start and low when done.
//   - multiplier / shift must be held stable until busy falls.
//   - p_out is valid from the moment busy falls until the next start.
//
// One element at a time, one small step per cycle (row by row):
//   MAX   COLS cycles        running maximum
//   EXP   5 cycles / elem    y, y * multiplier, round + shift, table read, shift + sum
//   DIV   31 cycles          restoring division, one quotient bit per cycle
//   NORM  COLS cycles        P = (e * r + half) >> 24
// = 7 * COLS + 31 cycles per row.
module softmax #(
    parameter int T         = 4,      // tile size of the GEMM
    parameter int ROWS      = 4,
    parameter int COLS      = 16,
    parameter int IN_WORDS  = ROWS * COLS,
    parameter int OUT_WORDS = ROWS * COLS / 4
) (
    input  logic clk,
    input  logic rst_n,

    input  logic [IN_WORDS-1:0]         write_en,
    input  logic [IN_WORDS-1:0][31:0]   data_in,

    input  logic        start,
    input  logic [31:0] multiplier,
    input  logic [5:0]  shift,
    output logic        busy,
    output logic [OUT_WORDS-1:0][31:0] p_out
);
    initial begin
        if (!(ROWS == T && COLS % T == 0) && !(COLS == T && ROWS <= T))
            $fatal(1, "softmax: need ROWS == T (whole tile rows) or COLS == T (rows of one tile)");
        if ((ROWS * COLS) % 4 != 0)
            $fatal(1, "softmax: ROWS * COLS must fill whole 32-bit words");
    end

    localparam int RW = (ROWS > 1) ? $clog2(ROWS) : 1;
    localparam int CW = $clog2(COLS);
    localparam int SW = CW + 16;                       // sum <= COLS * 2^15
    localparam logic [30:0] NUM = 31'd127 << 24;       // dividend of r

    typedef enum logic [3:0] {S_IDLE, S_MAX, S_EXP_Y, S_EXP_MUL, S_EXP_SHIFT, S_EXP_LOOK,
                              S_EXP_ACC, S_DIV, S_NORM} state_t;
    state_t state;

    logic [IN_WORDS-1:0][31:0] s_buf;                  // input tile row
    logic [RW-1:0]  row;
    logic [CW-1:0]  col;
    logic signed [31:0] maxv;
    logic [31:0]    y;
    logic [63:0]    prod, t;
    logic [15:0]    e_buf [COLS];                      // e of the current row
    logic [SW-1:0]  sum;
    logic [SW-1:0]  rem;                               // < sum
    /* verilator lint_off UNUSEDSIGNAL */
    logic [30:0]    quot;                              // r; only [15:0] can be non-zero
    /* verilator lint_on UNUSEDSIGNAL */
    logic [4:0]     div_i;
    logic [15:0]    rom_data;
    logic [OUT_WORDS*4-1:0][7:0] p_bytes;              // the output, byte by byte

    assign busy  = state != S_IDLE;
    assign p_out = p_bytes;

    // element (row, col) of the input buffer
    wire [31:0] in_index = 32'((int'(col) / T) * T * T + int'(row) * T + int'(col) % T);
    wire signed [31:0] s_cur = s_buf[in_index];

    softmax_exp_rom u_rom (.clk, .addr(t[7:0]), .data(rom_data));

    // e = 2^-t: table entry for the fraction, shifted by the integer part
    wire [55:0] t_int = t[63:8];
    wire [15:0] e_cur = (t_int < 56'd16) ? (rom_data >> t[11:8]) : 16'd0;

    // one division step: bring down the next dividend bit, subtract if it fits
    wire [SW:0] rem_next = {rem, NUM[div_i]};

    // P = (e * r + 2^23) >> 24; r < 2^16, so 16 x 16 bits are enough
    /* verilator lint_off UNUSEDSIGNAL */
    wire [31:0] p_full = 32'(e_buf[col]) * 32'(quot[15:0]) + (32'd1 << 23);   // [23:0] dropped
    /* verilator lint_on UNUSEDSIGNAL */
    wire [7:0]  p_cur  = p_full[31:24];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s_buf <= '0;
        end else begin
            for (int i = 0; i < IN_WORDS; i++)
                if (write_en[i]) s_buf[i] <= data_in[i];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            row   <= '0;
            col   <= '0;
            maxv  <= '0;
            y     <= '0;
            prod  <= '0;
            t     <= '0;
            sum   <= '0;
            rem   <= '0;
            quot  <= '0;
            div_i <= '0;
            p_bytes <= '0;
            for (int i = 0; i < COLS; i++) e_buf[i] <= '0;
        end else begin
            case (state)
                S_IDLE: if (start) begin
                    row   <= '0;
                    col   <= '0;
                    state <= S_MAX;
                end

                S_MAX: begin
                    if (col == '0 || s_cur > maxv) maxv <= s_cur;
                    if (int'(col) == COLS - 1) begin
                        col   <= '0;
                        sum   <= '0;
                        state <= S_EXP_Y;
                    end else col <= col + CW'(1);
                end

                S_EXP_Y: begin
                    y     <= maxv - s_cur;                      // >= 0, fits 32 bits unsigned
                    state <= S_EXP_MUL;
                end

                S_EXP_MUL: begin
                    prod  <= 64'(y) * 64'(multiplier);          // < 2^63
                    state <= S_EXP_SHIFT;
                end

                S_EXP_SHIFT: begin
                    t     <= (shift == 6'd0) ? prod : (prod + (64'd1 << (shift - 6'd1))) >> shift;
                    state <= S_EXP_LOOK;
                end

                S_EXP_LOOK: state <= S_EXP_ACC;                 // ROM reads t[7:0]

                S_EXP_ACC: begin
                    e_buf[col] <= e_cur;
                    sum        <= sum + SW'(e_cur);
                    if (int'(col) == COLS - 1) begin
                        rem   <= '0;
                        quot  <= '0;
                        div_i <= 5'd30;
                        state <= S_DIV;
                    end else begin
                        col   <= col + CW'(1);
                        state <= S_EXP_Y;
                    end
                end

                S_DIV: begin
                    if (rem_next >= (SW+1)'(sum)) begin
                        rem         <= SW'(rem_next - (SW+1)'(sum));
                        quot[div_i] <= 1'b1;
                    end else begin
                        rem <= SW'(rem_next);                  // top bit is 0 here
                    end
                    if (div_i == 5'd0) begin
                        col   <= '0;
                        state <= S_NORM;
                    end else div_i <= div_i - 5'd1;
                end

                S_NORM: begin
                    p_bytes[(int'(col) / T) * T * T + int'(row) * T + int'(col) % T] <= p_cur;
                    if (int'(col) == COLS - 1) begin
                        col <= '0;
                        if (int'(row) == ROWS - 1) state <= S_IDLE;
                        else begin
                            row   <= row + RW'(1);
                            state <= S_MAX;
                        end
                    end else col <= col + CW'(1);
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
