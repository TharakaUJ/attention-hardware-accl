`timescale 1ps/1ps
// AXI4 master moving words between system memory and the unified memory interface.
//
//   cmd_write = 0 : load,  memory -> write_bus[cmd_index ...]
//   cmd_write = 1 : store, read_bus[cmd_index ...] -> memory
//
// cmd_done pulses once per command; cmd_error is valid in that same cycle.
// INCR bursts, one outstanding, never crossing a 4 KB boundary.
// read_bus must stay stable during a store.
module axi4_master #(
    parameter int ADDR_WIDTH = 32,
    parameter int WRITE_SIZE = 24,   // words on write_bus
    parameter int READ_SIZE  = 16,   // words on read_bus
    parameter int MAX_BURST  = 16    // 1..256
) (
    input  logic                  ACLK,
    input  logic                  ARESETN,

    // controller
    input  logic                  cmd_valid,
    output logic                  cmd_ready,
    input  logic                  cmd_write,
    input  logic [ADDR_WIDTH-1:0] cmd_addr,    // byte address, bits [1:0] ignored
    input  logic [15:0]           cmd_index,   // first buffer word
    input  logic [15:0]           cmd_words,   // number of 32-bit words
    output logic                  cmd_done,
    output logic                  cmd_error,

    // unified memory interface
    output logic [WRITE_SIZE-1:0][31:0] write_bus,
    output logic [WRITE_SIZE-1:0] write_en,
    input  logic [READ_SIZE-1:0][31:0] read_bus,

    // AXI4
    output logic [ADDR_WIDTH-1:0] M_AWADDR,
    output logic [7:0]            M_AWLEN,
    output logic [2:0]            M_AWSIZE,
    output logic [1:0]            M_AWBURST,
    output logic                  M_AWVALID,
    input  logic                  M_AWREADY,
    output logic [31:0]           M_WDATA,
    output logic [3:0]            M_WSTRB,
    output logic                  M_WLAST,
    output logic                  M_WVALID,
    input  logic                  M_WREADY,
    input  logic [1:0]            M_BRESP,
    input  logic                  M_BVALID,
    output logic                  M_BREADY,
    output logic [ADDR_WIDTH-1:0] M_ARADDR,
    output logic [7:0]            M_ARLEN,
    output logic [2:0]            M_ARSIZE,
    output logic [1:0]            M_ARBURST,
    output logic                  M_ARVALID,
    input  logic                  M_ARREADY,
    input  logic [31:0]           M_RDATA,
    input  logic [1:0]            M_RRESP,
    input  logic                  M_RLAST,
    input  logic                  M_RVALID,
    output logic                  M_RREADY
);
    typedef enum logic [2:0] {IDLE, CALC, AR, R, W, B, DONE} state_t;
    state_t state;

    logic                  is_write, err, w_active;
    logic [ADDR_WIDTH-1:0] addr;
    int                    index, remaining, len, beat;

    // next burst: limited by words left, MAX_BURST and the 4 KB boundary
    wire [9:0] word_in_4k = addr[11:2];
    int to_4k, next_len;
    always @* begin
        to_4k    = 1024 - word_in_4k;
        next_len = remaining;
        if (next_len > MAX_BURST) next_len = MAX_BURST;
        if (next_len > to_4k)     next_len = to_4k;
    end

    wire cmd_bad = int'(cmd_index) + int'(cmd_words) >
                   (cmd_write ? READ_SIZE : WRITE_SIZE);
    wire last    = beat == len - 1;

    assign cmd_ready = state == IDLE;
    assign cmd_done  = state == DONE;
    assign cmd_error = state == DONE && err;

    assign M_AWADDR  = addr;
    assign M_ARADDR  = addr;
    assign M_AWLEN   = 8'(len - 1);
    assign M_ARLEN   = 8'(len - 1);
    assign M_AWSIZE  = 3'b010;
    assign M_ARSIZE  = 3'b010;
    assign M_AWBURST = 2'b01;
    assign M_ARBURST = 2'b01;
    assign M_ARVALID = state == AR;
    assign M_RREADY  = state == R;
    // AW and W run independently: a slave may wait for W before accepting AW
    assign M_WVALID  = state == W && w_active;
    assign M_WDATA   = read_bus[index];
    assign M_WSTRB   = 4'hF;
    assign M_WLAST   = M_WVALID && last;
    assign M_BREADY  = state == B;

    wire aw_fire = M_AWVALID && M_AWREADY;
    wire w_fire  = M_WVALID && M_WREADY;

    always_ff @(posedge ACLK or negedge ARESETN) begin
        if (!ARESETN) begin
            state     <= IDLE;
            is_write  <= 1'b0;
            err       <= 1'b0;
            w_active  <= 1'b0;
            M_AWVALID <= 1'b0;
            addr      <= '0;
            index     <= 0;
            remaining <= 0;
            len       <= 1;
            beat      <= 0;
            for (int i = 0; i < WRITE_SIZE; i++) begin
                write_bus[i] <= '0;
                write_en[i]  <= 1'b0;
            end
        end else begin
            for (int i = 0; i < WRITE_SIZE; i++) write_en[i] <= 1'b0;

            case (state)
                IDLE: if (cmd_valid) begin
                    is_write  <= cmd_write;
                    addr      <= {cmd_addr[ADDR_WIDTH-1:2], 2'b00};
                    index     <= int'(cmd_index);
                    remaining <= int'(cmd_words);
                    err       <= cmd_bad;
                    if (cmd_bad || cmd_words == 0) state <= DONE;
                    else state <= CALC;
                end

                CALC: begin
                    len  <= next_len;
                    beat <= 0;
                    if (is_write) begin
                        M_AWVALID <= 1'b1;
                        w_active  <= 1'b1;
                        state     <= W;
                    end else begin
                        state <= AR;
                    end
                end

                AR: if (M_ARREADY) state <= R;

                R: if (M_RVALID) begin
                    // after a bad beat, drain the burst without writing
                    if (M_RRESP[1] || (M_RLAST != last)) err <= 1'b1;
                    if (!err && !M_RRESP[1]) begin
                        write_bus[index] <= M_RDATA;
                        write_en[index]  <= 1'b1;
                    end
                    index     <= index + 1;
                    remaining <= remaining - 1;
                    addr      <= addr + ADDR_WIDTH'(4);
                    beat      <= beat + 1;
                    if (last)
                        if (remaining == 1 || err || M_RRESP[1]) state <= DONE;
                        else state <= CALC;
                end

                W: begin
                    if (aw_fire) M_AWVALID <= 1'b0;
                    if (w_fire) begin
                        if (last) w_active <= 1'b0;
                        else begin
                            index <= index + 1;
                            beat  <= beat + 1;
                        end
                    end
                    if ((!M_AWVALID || aw_fire) && (!w_active || (w_fire && last)))
                        state <= B;
                end

                B: if (M_BVALID) begin
                    if (M_BRESP[1]) err <= 1'b1;
                    // index stopped on the last beat; addr is still the burst start
                    index     <= index + 1;
                    remaining <= remaining - len;
                    addr      <= addr + ADDR_WIDTH'(len * 4);
                    if (remaining == len || M_BRESP[1]) state <= DONE;
                    else state <= CALC;
                end

                DONE: state <= IDLE;

                default: state <= IDLE;
            endcase
        end
    end
endmodule