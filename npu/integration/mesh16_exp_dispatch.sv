`timescale 1ns/1ps
// Experimental, isolated companion to mesh16_vector. In-order single slot.
// Direct the 15 default ops to the unchanged vector unit. Only VEXP executes
// in the candidate, one column per clock for each of the 16 rows.
`ifdef MESH16_EXPERIMENTAL_EXP
module mesh16_exp_dispatch (
    input wire clk,rst_n,in_valid,in_bf16,
    output wire in_ready,
    input wire [63:0] in_word,
    input wire [8191:0] in_a,in_b,
    output wire out_valid,out_illegal,
    input wire out_ready,
    output wire [3:0] out_dst,
    output wire [8191:0] out_data
);
    reg busy,pending,bad;
    reg [8191:0] src;
    reg [3:0] dest,column;
    wire is_exp=in_word[63:56]==53;
    wire legal=(in_word[55:52]==0 && in_word[47:44]==0 && in_word[39:0]==0);
    wire normal_ready,normal_valid,normal_illegal;
    wire [3:0] normal_dst;
    wire [8191:0] normal_data,result;
    wire vacant=!busy && !pending;
    mesh16_vector base (
        .clk,.rst_n,.in_bf16,.in_word,.in_a,.in_b,
        .in_valid(in_valid && !is_exp && vacant),.in_ready(normal_ready),
        .out_ready(out_ready && vacant),.out_valid(normal_valid),
        .out_illegal(normal_illegal),.out_dst(normal_dst),.out_data(normal_data)
    );
    assign in_ready=vacant && normal_ready;
    assign out_valid=rst_n && (pending || normal_valid);
    assign out_illegal=pending ? bad : normal_illegal;
    assign out_data=pending ? result : normal_data;
    assign out_dst=pending ? dest : normal_dst;

    always @(posedge clk) begin
        if (!rst_n) begin
            busy<=0;
            pending<=0;
            bad<=0;
            column<=0;
            dest<=0;
        end else if (in_valid && in_ready && is_exp) begin
            busy<=legal;
            pending<=!legal;
            bad<=!legal;
            column<=0;
            src<=in_a;
            dest<=in_word[51:48];
        end else if (busy) begin
            column<=column+1'b1;
            if (column==15) begin
                busy<=0;
                pending<=1;
            end
        end else if (out_ready) pending<=0;
    end
    for (genvar r=0;r<16;r=r+1) begin : exponent
        reg [511:0] row;
        wire [31:0] x=busy ? src[r*512+column*32+:32] : 32'd0;
        wire [31:0] y=mesh16_exp::exp32(x);
        always @(posedge clk) if (rst_n && busy) row[column*32+:32]<=y;
        assign result[r*512+:512]=row;
    end
endmodule
`endif
