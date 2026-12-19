`timescale 1ps/1ps

// Instruction-driven controller.
//
// The host writes INST_ADDR / INST_LEN and START. The controller fetches that
// block into the instruction buffer, then executes it one instruction at a time.
//
// Instruction = 2 words:
//   word0 [31:28] opcode   [27] accumulate (GEMM)   [7:0] length in words (FETCH)
//   word1         byte address in system memory (unused by GEMM / HALT);
//                 multiplier for REQUANT
//
//   0  HALT      end of program, raises done
//   1  LOAD_ACT  system memory -> activation tile buffer
//   2  LOAD_WGT  system memory -> weight tile buffer
//   3  GEMM      run one tile; accumulate=1 adds onto the previous result
//   4  STORE     result buffer -> system memory
//   6  REQUANT  word0 [27] relu  [15:8] zero_point  [5:0] shift (0..62), word1 multiplier.
//               Runs the quantizer on the current result buffer (see quantizer.sv).
//   7  STORE_Q  quantizer output (int8 tile, 4 words) -> system memory at word1
//   5  FETCH     load `length` words from `address` over the instruction buffer
//                and continue from its first word. Must be the last instruction
//                of its block: the buffer is overwritten while it executes.
//   8  LOAD_SM   system memory -> softmax input (SM_IN_SIZE words of S, as STORE wrote
//                them: one tile row on a 4 x 4 array, one row on 16 x 16)
//   9  SOFTMAX   word0 [5:0] shift (0..62), word1 multiplier. Runs the softmax unit on
//                the loaded tile row (see softmax.sv).
//  10  STORE_P   softmax output (SM_OUT_SIZE words: int8 P tiles, LOAD_ACT layout)
//                -> system memory at word1
//
// Errors (all end the job with done + error): bad opcode, bad FETCH length, a failed
// AXI command, or running past the end of the fetched block without HALT/FETCH.
// Only one thing runs at a time, so loads never race with GEMM.
module controller #(
    parameter int ACT_BUFFER_SIZE    = 4,
    parameter int WGT_BUFFER_SIZE    = 4,
    parameter int INST_BUFFER_SIZE   = 16,
    parameter int RESULT_BUFFER_SIZE = 16,
    parameter int QUANT_BUFFER_SIZE  = 4,
    parameter int SM_IN_SIZE         = 64,
    parameter int SM_OUT_SIZE        = 16,
    parameter int INST_ADDR_W = $clog2(INST_BUFFER_SIZE),
    parameter int PC_W        = INST_ADDR_W + 1
) (
    input  logic clk,
    input  logic rst_n,

    // AXI4-Lite slave registers
    input  logic        start,
    input  logic [31:0] inst_addr,
    input  logic [31:0] inst_len,
    output logic        busy,
    output logic        done,
    output logic        error,

    // instruction buffer
    output logic [INST_ADDR_W-1:0] rd_addr,
    input  logic [31:0]            inst_word0,
    input  logic [31:0]            inst_word1,

    // AXI4 master commands
    output logic        cmd_valid,
    input  logic        cmd_ready,
    output logic        cmd_write,
    output logic [31:0] cmd_addr,
    output logic [15:0] cmd_index,
    output logic [15:0] cmd_words,
    input  logic        cmd_done,
    input  logic        cmd_error,

    // gemm
    output logic        gemm_start,
    output logic        gemm_accumulate,
    input  logic        gemm_busy,

    // quantizer
    output logic        quant_start,
    input  logic        quant_busy,
    output logic [31:0] quant_multiplier,
    output logic [5:0]  quant_shift,
    output logic [7:0]  quant_zero_point,
    output logic        quant_relu,

    // softmax
    output logic        sm_start,
    input  logic        sm_busy,
    output logic [31:0] sm_multiplier,
    output logic [5:0]  sm_shift
);
    localparam logic [3:0] OP_HALT = 4'd0, OP_LOAD_ACT = 4'd1, OP_LOAD_WGT = 4'd2,
                           OP_GEMM = 4'd3, OP_STORE = 4'd4, OP_FETCH = 4'd5,
                           OP_REQUANT = 4'd6, OP_STORE_Q = 4'd7,
                           OP_LOAD_SM = 4'd8, OP_SOFTMAX = 4'd9, OP_STORE_P = 4'd10;

    // buffer word indices on the memory interface (see unified_memory_interface.sv)
    localparam int WGT_BASE    = ACT_BUFFER_SIZE;
    localparam int INST_BASE   = ACT_BUFFER_SIZE + WGT_BUFFER_SIZE;
    localparam int SM_IN_BASE  = INST_BASE + INST_BUFFER_SIZE;
    localparam int SM_OUT_BASE = RESULT_BUFFER_SIZE + QUANT_BUFFER_SIZE;

    typedef enum logic [3:0] {S_IDLE, S_CMD, S_CMD_WAIT, S_DECODE,
                              S_GEMM_START, S_GEMM_WAIT,
                              S_QUANT_START, S_QUANT_WAIT,
                              S_SM_START, S_SM_WAIT, S_FINISH} state_t;
    state_t state;

    logic [PC_W-1:0] pc;            // word index of the next instruction
    logic [PC_W-1:0] valid_words;   // words of the buffer that hold the current block
    logic            err;

    logic        c_write;
    logic [31:0] c_addr;
    logic [15:0] c_index, c_words;   // buffer words: first, count

    assign busy            = state != S_IDLE;
    assign rd_addr         = pc[INST_ADDR_W-1:0];
    assign cmd_valid       = state == S_CMD;
    assign cmd_write       = c_write;
    assign cmd_addr        = c_addr;
    assign cmd_index       = c_index;
    assign cmd_words       = c_words;
    assign gemm_start      = state == S_GEMM_START;
    assign quant_start     = state == S_QUANT_START;
    assign sm_start        = state == S_SM_START;

    wire [3:0] opcode = inst_word0[31:28];

    // a block is whole instructions: even, non-zero, fits the buffer
    function automatic logic len_ok(input logic [31:0] n);
        return n != 0 && !n[0] && n <= 32'(INST_BUFFER_SIZE);
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= S_IDLE;
            pc              <= '0;
            valid_words     <= '0;
            err             <= 1'b0;
            done            <= 1'b0;
            error           <= 1'b0;
            c_write         <= 1'b0;
            c_addr          <= '0;
            c_index         <= '0;
            c_words         <= '0;
            gemm_accumulate <= 1'b0;
            quant_multiplier <= '0;
            quant_shift      <= '0;
            quant_zero_point <= '0;
            quant_relu       <= 1'b0;
            sm_multiplier    <= '0;
            sm_shift         <= '0;
        end else begin
            done  <= 1'b0;
            error <= 1'b0;

            case (state)
                S_IDLE: if (start) begin
                    err <= 1'b0;
                    pc  <= '0;
                    if (len_ok(inst_len)) begin
                        c_write     <= 1'b0;
                        c_addr      <= inst_addr;
                        c_index     <= 16'(INST_BASE);
                        c_words     <= 16'(inst_len[7:0]);
                        valid_words <= PC_W'(inst_len);
                        state       <= S_CMD;
                    end else begin
                        err   <= 1'b1;
                        state <= S_FINISH;
                    end
                end

                S_CMD: if (cmd_ready) state <= S_CMD_WAIT;

                S_CMD_WAIT: if (cmd_done) begin
                    if (cmd_error) begin
                        err   <= 1'b1;
                        state <= S_FINISH;
                    end else begin
                        state <= S_DECODE;
                    end
                end

                S_DECODE: begin
                    if (int'(pc) + 2 > int'(valid_words)) begin
                        // fell off the block without HALT or FETCH
                        err   <= 1'b1;
                        state <= S_FINISH;
                    end else begin
                        pc <= pc + PC_W'(2);
                        case (opcode)
                            OP_HALT: state <= S_FINISH;

                            OP_LOAD_ACT: begin
                                c_write <= 1'b0;
                                c_addr  <= inst_word1;
                                c_index <= 16'(0);
                                c_words <= 16'(ACT_BUFFER_SIZE);
                                state   <= S_CMD;
                            end

                            OP_LOAD_WGT: begin
                                c_write <= 1'b0;
                                c_addr  <= inst_word1;
                                c_index <= 16'(WGT_BASE);
                                c_words <= 16'(WGT_BUFFER_SIZE);
                                state   <= S_CMD;
                            end

                            OP_STORE: begin
                                c_write <= 1'b1;
                                c_addr  <= inst_word1;
                                c_index <= 16'(0);
                                c_words <= 16'(RESULT_BUFFER_SIZE);
                                state   <= S_CMD;
                            end

                            OP_GEMM: begin
                                gemm_accumulate <= inst_word0[27];
                                state           <= S_GEMM_START;
                            end

                            OP_STORE_Q: begin
                                c_write <= 1'b1;
                                c_addr  <= inst_word1;
                                c_index <= 16'(RESULT_BUFFER_SIZE);
                                c_words <= 16'(QUANT_BUFFER_SIZE);
                                state   <= S_CMD;
                            end

                            OP_REQUANT: begin
                                if (inst_word0[5:0] == 6'd63) begin
                                    err   <= 1'b1;      // shift range is 0..62
                                    state <= S_FINISH;
                                end else begin
                                    quant_relu       <= inst_word0[27];
                                    quant_zero_point <= inst_word0[15:8];
                                    quant_shift      <= inst_word0[5:0];
                                    quant_multiplier <= inst_word1;
                                    state            <= S_QUANT_START;
                                end
                            end

                            OP_LOAD_SM: begin
                                c_write <= 1'b0;
                                c_addr  <= inst_word1;
                                c_index <= 16'(SM_IN_BASE);
                                c_words <= 16'(SM_IN_SIZE);
                                state   <= S_CMD;
                            end

                            OP_SOFTMAX: begin
                                if (inst_word0[5:0] == 6'd63) begin
                                    err   <= 1'b1;      // shift range is 0..62
                                    state <= S_FINISH;
                                end else begin
                                    sm_shift      <= inst_word0[5:0];
                                    sm_multiplier <= inst_word1;
                                    state         <= S_SM_START;
                                end
                            end

                            OP_STORE_P: begin
                                c_write <= 1'b1;
                                c_addr  <= inst_word1;
                                c_index <= 16'(SM_OUT_BASE);
                                c_words <= 16'(SM_OUT_SIZE);
                                state   <= S_CMD;
                            end

                            OP_FETCH: begin
                                if (len_ok(32'(inst_word0[7:0]))) begin
                                    c_write     <= 1'b0;
                                    c_addr      <= inst_word1;
                                    c_index     <= 16'(INST_BASE);
                                    c_words     <= 16'(inst_word0[7:0]);
                                    valid_words <= PC_W'(inst_word0[7:0]);
                                    pc          <= '0;   // new block starts at word 0
                                    state       <= S_CMD;
                                end else begin
                                    err   <= 1'b1;
                                    state <= S_FINISH;
                                end
                            end

                            default: begin
                                err   <= 1'b1;
                                state <= S_FINISH;
                            end
                        endcase
                    end
                end

                // gemm_start is high for this one cycle; busy is high the next
                S_GEMM_START: state <= S_GEMM_WAIT;
                S_GEMM_WAIT:  if (!gemm_busy) state <= S_DECODE;

                // quant_start is high for this one cycle; busy is high the next
                S_QUANT_START: state <= S_QUANT_WAIT;
                S_QUANT_WAIT:  if (!quant_busy) state <= S_DECODE;

                // sm_start is high for this one cycle; busy is high the next
                S_SM_START: state <= S_SM_WAIT;
                S_SM_WAIT:  if (!sm_busy) state <= S_DECODE;

                S_FINISH: begin
                    done  <= 1'b1;
                    error <= err;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
