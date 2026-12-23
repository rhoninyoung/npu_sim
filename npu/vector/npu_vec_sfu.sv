`timescale 1ns/1ps
// One restoring step per clock. The owner supplies a common phase for
// all 16 rows. Restart at 0 for sqrt+reciprocal or 26 for reciprocal.
// Reset only the owner's valid state. Each pass initializes its own data.
module npu_vec_sfu(
    input wire clk, rsqrt,
    input wire [5:0] phase,
    input wire [31:0] x,
    output reg [31:0] result
);
    import npu_fp::*;
    import npu_vec_fp::*;
    reg [31:0] arg;
    wire [23:0] sig={|arg[30:23],arg[22:0]};
    wire [4:0] shift=leading({sig,8'd0});
    wire [23:0] normalized=sig<<shift;
    wire signed [9:0] exponent=unbiased(arg[30:23])-signed_shift(shift);

    reg [47:0] rad;
    reg [23:0] root;
    reg [25:0] residue;
    reg [7:0] root_bias;
    wire [25:0] pair=(residue<<2) | {24'd0,rad[47:46]};
    wire [25:0] trial={root,2'b01};
    wire [24:0] rounded={1'b0,root}+{24'd0,residue>{2'd0,root}};
    // Round sqrt to binary32 *before* normalizing the reciprocal operand.
    // Preserve negative zero so its reciprocal is negative infinity.
    wire [31:0] root_fp=arg[30:0]==0 ? arg :
        arg[31] || nan32(arg[30:0]) ? QNAN : &arg[30:23] ? arg :
        {1'b0,root_bias,23'd0}+{7'd0,rounded};

    reg [23:0] divisor;
    reg [24:0] rem;
    reg [27:0] quotient;
    reg signed [9:0] inv_exp;
    wire power_two=normalized==24'h800000;
    wire [24:0] den={1'b0,divisor};
    wire [24:0] rest=rem>=den ? rem-den : rem;
    reg [39:0] packed_inv;
    always @(posedge clk) begin
        if (phase==0) arg<=x;
        if (phase==1) begin
            rad<=exponent[0] ? {normalized,24'd0} : {1'b0,normalized,23'd0};
            root_bias<=8'((exponent>>>1)+10'sd126);
            root<=0;
            residue<=0;
        end else if (phase>=2 && phase<=25) begin
            residue<=pair>=trial ? pair-trial : pair;
            root<=(root<<1) | {23'd0,pair>=trial};
            rad<=rad<<2;
        end
        if (phase==26) arg<=rsqrt ? root_fp : x;
        if (phase==27) begin
            divisor<=normalized;
            inv_exp<=-exponent-(power_two ? 10'sd0 : 10'sd1);
            rem<=power_two ? 25'h0800000 : 25'h1000000;
            quotient<=0;
        end else if (phase>=28 && phase<=55) begin
            rem<=rest<<1;
            quotient<=(quotient<<1) | {27'd0,rem>=den};
        end
        // The last remainder is smaller than a 24-bit divisor. Shifting
        // it once more in the 25-bit register preserves the sticky bit.
        if (phase==56) packed_inv<=normalized_fp(arg[31],inv_exp,quotient | {27'd0,|rem});
        if (phase==57) begin
            if (nan32(arg[30:0])) result<=QNAN;
            else if (arg[30:0]==0) result<={arg[31],8'hff,23'd0};
            else if (&arg[30:23]) result<={arg[31],31'd0};
            else result<=finish_c(round_c(packed_inv));
        end
    end
endmodule
