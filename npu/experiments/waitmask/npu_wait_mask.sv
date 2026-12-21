`timescale 1ns/1ps
// Isolated WAIT.M transition. No change to the deployed V0.2 decoder.
// The parent owns the registers. Only a release bit publishes a DMA result.
module npu_wait_mask (
    input wire cmd_valid, cancel, sink_ready,
    input wire [63:0] word,
    input wire [3:0] busy, complete, dma_done,
    output wire trap, issue_valid, fire,
    output wire [3:0] publish, next_busy, next_complete
);
    wire [3:0] mask=word[51:48];
    wire illegal=word[63:56]!=8'h04 || word[55:52]!=0 || word[47:0]!=0 ||
                 mask==0 || |(mask & ~busy);
    assign trap=(cmd_valid && illegal) || |(complete & ~busy) ||
                |(dma_done & (~busy | complete));
    // Do not bypass a completion arriving on the current edge.
    assign issue_valid=cmd_valid && !cancel && !trap && (complete & mask)==mask;
    assign fire=issue_valid && sink_ready;
    assign publish=fire ? mask : 0;
    assign next_busy=busy & ~publish;
    assign next_complete=(trap || cancel) ? complete : (complete | dma_done) & ~publish;
endmodule
