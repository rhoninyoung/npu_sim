`timescale 1ns/1ps
// Six stages, one column per cycle. The owner holds the opcode through
// the drain. Only the owner tracks validity, including on a reset.
module npu_vec_alu(
    input wire clk, multiply,
    input wire [31:0] x,y,
    output reg [31:0] result
);
    import npu_fp::*;
    import npu_vec_fp::*;
    reg [31:0] a,b;
    wire [23:0] ax={|a[30:23],a[22:0]}, bx={|b[30:23],b[22:0]};
    wire [4:0] sa=leading({ax,8'd0}), sb=leading({bx,8'd0});
    wire ai=&a[30:23], bi=&b[30:23];
    // The matrix adder accepts an exact left operand at biased exponent
    // one for a subnormal. Appending four zero bits introduces no rounding.
    wire [39:0] left={a[31],nan32(a[30:0]),ai,
        |a[30:23] ? {1'b0,a[30:23]} : 9'd1,ax,4'd0};
    reg [73:0] cmp;
    reg [68:0] aligned;
    reg [46:0] sum;
    reg [39:0] addend;

    reg [23:0] mx,my;
    reg signed [9:0] ex,ey,ep,em;
    reg [47:0] product;
    reg [27:0] mantissa;
    reg [2:0] flags1,flags2,flags3;
    reg [39:0] multiplied;
    // Multiplication carries the exact 48-bit product to normalization.
    // Fold discarded bits into sticky before shifting into the subnormal range.
    wire [39:0] finite=normalized_fp(flags3[0],em,mantissa);
    always @(posedge clk) begin
        a<=x;
        b<=y;

        cmp<=compare_pc({left,b});
        aligned<=align_pc(cmp);
        sum<=sum_clz(sum_pc(aligned));
        addend<=normalize_c(sum);

        mx<=ax<<sa;
        my<=bx<<sb;
        ex<=unbiased(a[30:23])-signed_shift(sa);
        ey<=unbiased(b[30:23])-signed_shift(sb);
        flags1<={nan32(a[30:0]) || nan32(b[30:0]) ||
                 (ai && !(|b[30:0])) || (bi && !(|a[30:0])),ai || bi,a[31]^b[31]};
        flags2<=flags1;
        product<=mx*my;
        ep<=ex+ey;
        flags3<=flags2;
        mantissa<=product[47] ? {product[47:21],|product[20:0]} :
                               {product[46:20],|product[19:0]};
        em<=ep+(product[47] ? 10'sd1 : 10'sd0);
        multiplied<=finite | {flags3[2:1],38'd0};

        result<=finish_c(round_c(multiply ? multiplied : addend));
    end
endmodule
