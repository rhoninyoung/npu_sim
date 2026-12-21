`timescale 1ns/1ps
module npu_exp_lane(input wire [31:0] x,output wire [31:0] y);
    assign y=npu_exp::exp32(x);
endmodule
