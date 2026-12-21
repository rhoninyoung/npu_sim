`timescale 1ns/1ps
module mesh16_exp_lane(input wire [31:0] x,output wire [31:0] y);
    assign y=mesh16_exp::exp32(x);
endmodule
