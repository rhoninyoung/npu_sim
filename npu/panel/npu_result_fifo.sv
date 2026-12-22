`timescale 1ns/1ps
// Two disjoint halves per entry, each with one write and one read.
// Full result is written once, half an entry is sent each enabled cycle.
module npu_result_fifo #(parameter integer W=2048) (
    input wire clk,write,half,
    input wire [3:0] wr,rd,
    input wire [2*W-1:0] data,
    output wire [W-1:0] result
);
    logic [W-1:0] lo[0:15],hi[0:15];
    always @(posedge clk) if(write) begin
        lo[wr]<=data[W-1:0];
        hi[wr]<=data[2*W-1:W];
    end
    assign result=half ? hi[rd]:lo[rd];
endmodule
