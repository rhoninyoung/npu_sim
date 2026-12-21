`timescale 1ns/1ps
// Experimental completion-side adapter. A request takes a stamp on issue.
// Each independently completing (core, token) returns its original stamp.
// Original busy, complete and seq are registered; guard has no path from
// combinational issue_valid to the completion inputs of the issuing core.
module m16_dma_guard (
    input wire clk,rst_n,launch,
    input wire [15:0] issue_valid,sink_ready,
    input wire [15:0][63:0] decoded,
    input wire [15:0][19:0] seq,
    input wire [15:0][3:0] busy,complete,raw_done,
    input wire [15:0][3:0][51:0] returned_stamp,
    output wire [15:0][51:0] request_stamp,
    output wire [15:0][3:0] guarded_done,dropped,
    output reg [15:0][3:0] drop_sticky
);
    reg [31:0] generation;
    always @(posedge clk) begin
        if (!rst_n) generation<=0;
        else if (launch) generation<=generation+1'b1;
        if (!rst_n || launch) drop_sticky<=0;
        else drop_sticky<=drop_sticky | dropped;
    end
    for (genvar c=0;c<16;c=c+1) begin : core
        wire [7:0] op=decoded[c][63:56];
        wire dma_accept=issue_valid[c] && sink_ready[c] && (op==1 || op==2);
        assign request_stamp[c]={generation,seq[c]};
        for (genvar t=0;t<4;t=t+1) begin : slot
            reg [51:0] owner;
            always @(posedge clk) begin
                if (!rst_n) owner<=0;
                else if (dma_accept && decoded[c][49:48]==t)
                    owner<=request_stamp[c];
            end
            // Stray completions on idle/already complete slots must still
            // provoke the original controller's cause=1. Quarantine only the
            // ambiguous case of a different allocation on a live token.
            assign dropped[c][t]=rst_n && raw_done[c][t] && busy[c][t] &&
                    !complete[c][t] && returned_stamp[c][t]!=owner;
            assign guarded_done[c][t]=raw_done[c][t] && !dropped[c][t];
        end
    end
endmodule
