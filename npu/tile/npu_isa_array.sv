`timescale 1ns/1ps
// General 16-core matrix top. Fetch only from the 16 ordinary ROMs.
// Shared reads have the same eight 128 B data ports in both schedules.
// C uses two 256 B write banks at each slice. XY stores remain 128 B.
module npu_isa_array (
    input wire clk, rst_n, enable, bf16, step,
    input wire [16:0] shared_blocks,
    input wire [15:0][16:0] words,input wire [15:0][63:0] insn,
    output wire [15:0][15:0] pc,output wire [15:0] issued,
    input wire [7:0][1023:0] read_data,
    output wire [7:0][14:0] read_index,write_index,
    output wire [7:0][1023:0] write_data,output wire [7:0] we,
    output wire [7:0] rd,output wire [15:0] wr,
    output wire [14:0] wa[0:15],output wire [2047:0] dout[0:15],
    output wire busy,fault,done,
    output wire issue,zero_seed,store,output wire [15:0] retire,
    output wire [7:0] slot,dest,output wire [15:0] occupancy
);
    wire [15:0] requests,match;
    wire [63:0] word=insn[0];
    wire [7:0][14:0] xy;
    wire [14:0] ra[0:7];
    wire [1023:0] din[0:7];
    for(genvar z=0;z<16;z=z+1) begin:vote
        assign requests[z]=insn[z][63:56]==8'hd8;
        assign match[z]=insn[z]==word && words[z]==2 && pc[z]==0;
    end
    for(genvar p=0;p<8;p=p+1) begin:slice
        assign din[p]=read_data[p];
        assign read_index[p]=rd[p] ? ra[p]:xy[p];
    end
    wire [31:0] y=32'(word[47:38]),x=32'(word[31:22]),q=(32'(word[15:0])+15)/16;
    wire legal=&match && word[55:48]==0 && y!=0 && x!=0 && q!=0 &&
        word[37:32]==0 && word[21:16]==0 && y*x<=256 &&
        y*q+2*y*x<=8192 && x*q+2*y*x<=8192 &&
        4*(y+x)*q+16*y*x<=32'(shared_blocks) && shared_blocks<=65536;
    wire request=rst_n && enable && |requests;
    // Block every core on a split vote, including a peer presenting a
    // normal instruction. No DMA or panel read may escape that launch.
    wire bad=request && !legal;
    wire launch=request && legal && step;
    // All cores accept D8 at PC0. The existing issue/PC logic holds
    // the subsequent EXIT until every issued result reaches the edge.
    // Only the internal scheduler sees the 4x4 geometry. Software leaves
    // bits 55:48 clear and supplies the precision once for the launch.
    wire [63:0] schedule={8'hd8,3'd4,3'd4,1'b0,bf16,word[47:0]};
    wire rejected,failed,unused_published;
    wire run=enable && !bad && (!request || step);
    panel_array #(.COMPACT(1),.NATIVE(1)) machine(
        .clk,.reset(!rst_n),.fire(step),.start(launch),.cmd(schedule),
        .legacy(run),.legacy_bf(bf16),.words,.shared_blocks,.insn,.pc,.issued,
        .legacy_done(done),.read_index(xy),.write_index,.read_data,.write_data,.we,
        .rd,.ra,.din,.wr,.wa,.dout,.busy,.reject(rejected),.fault(failed),
        .done(unused_published),.issue,.zero_seed,.store,.retire,.slot,.dest,.occupancy);
    assign fault=bad || failed || rejected || (launch && !(&issued)) ||
                 (busy && (|issued || |we || !enable));
endmodule
