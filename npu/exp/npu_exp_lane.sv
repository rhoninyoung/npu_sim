`timescale 1ns/1ps
// One multiplier per row. The dispatcher's phase counter owns the
// schedule. No valid state lives here, even when the tile is flushed.
module npu_exp_lane(
    input wire clk, input wire [4:0] phase, input wire [31:0] x,
    output reg [31:0] y
);
    import npu_fp::*;
    import npu_vec_fp::*;
    import npu_exp::*;
    reg [31:0] arg;
    reg [57:0] a,b;
    reg [113:0] product;
    reg [64:0] magnitude,z;
    reg [57:0] e;
    reg [39:0] packed_exp;
    // The Q2.56 profile rounds products half up and retains 58 bits.
    // Range reduction instead truncates the magnitude before negation.
    wire [57:0] q=product[113:56]+{57'd0,product[55]};
    wire signed [9:0] k=$signed({z[64],z[64:56]});
    wire [27:0] mant=e[57] ? {e[57:31],|e[30:0]} : {e[56:30],|e[29:0]};
    reg [57:0] coefficient;
    always @* begin
        case (phase)
            6: coefficient=C7;
            8: coefficient=C6;
            10: coefficient=C5;
            12: coefficient=C4;
            14: coefficient=C3;
            16: coefficient=C2;
            18: coefficient=C1;
            default: coefficient=C0;
        endcase
    end
    always @(posedge clk) begin
        product<=a*b;
        if (phase==0) begin
            arg<=x;
            a<={34'd0,1'b1,x[22:0]};
            b<=LOG2_E;
        end
        if (phase==2) magnitude<=65'(product>>(8'd150-arg[30:23]));
        if (phase==3) z<=arg[31] ? -magnitude : magnitude;
        if (phase==4) begin
            a<=C8;
            b<={6'd0,z[51:0]};
        end
        // Odd phases register the product. On the next even phase
        // advance Horner by one term, then switch to the table scale.
        if (phase>=6 && phase<=20 && !phase[0]) begin
            a<=coefficient+q;
            if (phase==20) b<=table16(z[55:52]);
        end
        if (phase==22) e<=q;
        if (phase==23) packed_exp<=normalized_fp(1'b0,k+(e[57] ? 10'sd1 : 10'sd0),mant);
        if (phase==24) begin
            if (nan32(arg[30:0])) y<=QNAN;
            else if (arg[30:23]>=134) y<=arg[31] ? 32'd0 : 32'h7f80_0000;
            else if (arg[30:23]<100) y<=32'h3f80_0000;
            else y<=finish_c(round_c(packed_exp));
        end
    end
endmodule
