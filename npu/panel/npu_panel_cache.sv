`timescale 1ns/1ps
// One 128-byte bank per tile quarter. Eight rows per bank (circular tile slots).
// Shallow 1R1W register files, explicitly asynchronous reads. Same-slot
// overlap on a valid consumer is prohibited by the panel scheduler.
module npu_panel_cache #(parameter integer W=1024) (
    input wire clk,write,
    input wire [4:0] wr,
    input wire [2:0] rd,
    input wire [W-1:0] data,
    output wire [4*W-1:0] tile
);
    for(genvar i=0;i<4;i=i+1) begin:bank
        logic [W-1:0] mem[0:7];
        always @(posedge clk) if(write && wr[1:0]==i) mem[wr[4:2]]<=data;
        assign tile[W*i+:W]=mem[rd];
    end
endmodule
