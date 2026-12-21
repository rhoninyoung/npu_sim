`timescale 1ns/1ps
// One full 16x16 output tile, 16 increasing K updates. Inputs are VLM FP32
// columns and rows; quantization takes place at operand use. K_PAR divides
// 16. The default accepts a single outer product per non-stalled cycle.
module mesh16_fp_tile #(
    parameter integer K_PAR = 1
) (
    input  wire clk, rst_n,
    input  wire in_valid, in_bf16, in_zero,
    output wire in_ready,
    input  wire [K_PAR*16*32-1:0] in_a, in_b,
    input  wire [8191:0] in_acc,
    output wire out_valid, out_bf16,
    input  wire out_ready,
    output wire [8191:0] out_acc,
    output wire [4095:0] out_store
);
    import mesh16_fp::*;
    localparam logic [3:0] LAST = 4'(16/K_PAR - 1);
    logic [3:0] beat;
    logic bf16, pending;
    wire accept = in_valid && in_ready;
    wire first = beat == 0;
    wire bf = first ? in_bf16 : bf16;

    assign in_ready = rst_n && (!pending || out_ready);
    assign out_valid = rst_n && pending;
    assign out_bf16 = bf16;
    always @(posedge clk) begin
        if (!rst_n) begin
            beat <= 0;
            pending <= 0;
            bf16 <= 0;
        end else if (accept) begin
            if (first) bf16 <= in_bf16;
            pending <= beat == LAST;
            if (beat == LAST) beat <= 0;
            else beat <= beat + 1'b1;
        end else if (out_ready) pending <= 0;
    end

    wire [15:0] left [0:K_PAR*16-1], right [0:K_PAR*16-1];
    generate
        if (K_PAR != 1 && K_PAR != 2 && K_PAR != 4 && K_PAR != 8 && K_PAR != 16) begin : unsupported
            initial $fatal(1,"K_PAR must divide 16");
        end
        for (genvar i=0; i<K_PAR*16; i=i+1) begin : operands
            assign left[i]  = narrow(bf,in_a[32*i+:32]);
            assign right[i] = narrow(bf,in_b[32*i+:32]);
        end
        for (genvar m=0; m<16; m=m+1) begin : rows
            for (genvar n=0; n<16; n=n+1) begin : pe
                localparam integer INDEX = m*16+n;
                logic [31:0] acc;
                wire [31:0] chain [0:K_PAR];
                assign chain[0] = first ? (in_zero ? 32'd0 : in_acc[32*INDEX+:32]) : acc;
                for (genvar j=0; j<K_PAR; j=j+1) begin : lane
                    assign chain[j+1] = fma16(bf,left[j*16+m],right[j*16+n],chain[j]);
                end
                always @(posedge clk) begin
                    if (!rst_n) acc <= 0;
                    else if (accept) acc <= chain[K_PAR];
                end
                assign out_acc[32*INDEX+:32] = acc;
                assign out_store[16*INDEX+:16] = narrow(bf16,acc);
            end
        end
    endgenerate
endmodule
