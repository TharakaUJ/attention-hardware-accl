
module systolic_pe #(
    parameter int DATA_WIDTH = 8,
    parameter int ACCUM_WIDTH = 32
)(
    input  logic clk,
    input  logic rst_n,
    input  logic en,
    input  logic clear,

    input  logic signed [DATA_WIDTH-1:0] act_in,
    input  logic signed [DATA_WIDTH-1:0] weight_in,

    input  logic act_valid_in,
    input  logic weight_valid_in,

    output logic signed [DATA_WIDTH-1:0] act_out,
    output logic signed [DATA_WIDTH-1:0] weight_out,

    output logic act_valid_out,
    output logic weight_valid_out,

    output logic signed [ACCUM_WIDTH-1:0] psum_out
);

    wire signed [2*DATA_WIDTH-1:0] product;
    assign product = act_in * weight_in;

    wire signed [ACCUM_WIDTH-1:0] product_ext;
    assign product_ext =
        {{(ACCUM_WIDTH-2*DATA_WIDTH){product[2*DATA_WIDTH-1]}},
          product};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            act_out         <= '0;
            weight_out      <= '0;
            act_valid_out   <= 1'b0;
            weight_valid_out <= 1'b0;
            psum_out        <= '0;
        end
        else if (clear) begin
            act_out         <= '0;
            weight_out      <= '0;
            act_valid_out   <= 1'b0;
            weight_valid_out <= 1'b0;
            psum_out        <= '0;
        end
        else if (en) begin
            // Forward operands
            act_out          <= act_in;
            weight_out       <= weight_in;

            act_valid_out    <= act_valid_in;
            weight_valid_out <= weight_valid_in;

            // Local accumulation
            if (act_valid_in && weight_valid_in)
                psum_out <= psum_out + product_ext;
        end
        else begin
            act_valid_out    <= 1'b0;
            weight_valid_out <= 1'b0;
        end
    end

endmodule
