`timescale 1ns/1ps
// 16-core matrix, vector and Q56 top. Fetch only from the 16 ordinary ROMs.
// Shared reads have the same eight 128 B data ports in both schedules.
// Width is a synthesis choice, independent of ISA and program contents.
module npu_isa_array #(
    parameter bit HALF_RETURN=0,
    localparam integer OUT_BITS=HALF_RETURN ? 1024:2048
) (
    input wire clk, rst_n, enable, bf16, step,
    input wire [16:0] shared_blocks,
    input wire [15:0][16:0] words,input wire [15:0][63:0] insn,
    output wire [15:0][15:0] pc,output wire [15:0] issued,
    input wire [7:0][1023:0] read_data,
    output wire [7:0][14:0] read_index,write_index,
    output wire [7:0][1023:0] write_data,output wire [7:0] we,
    output wire [7:0] rd,output wire [15:0] wr,
    output wire [14:0] wa[0:15],output wire [OUT_BITS-1:0] dout[0:15],
    output wire busy,fault,done,blocked,mesh_stall,bank_conflict,
    output wire issue,zero_seed,store,output wire [15:0] retire,
    output wire [7:0] slot,dest,output wire [15:0] occupancy
);
    // Borrow the existing ROM port for one lookahead beat. The core
    // PCs stay at zero until all 16 tails have been checked. Replay
    // the saved head and the exact validated EXIT, never live ROM data.
    localparam [2:0] HEAD=0, TAIL=1, READY=2, ACTIVE=3, REJECT=4, BOUNDS=5;
    logic [2:0] wait_count;
    localparam [63:0] EXIT_WORD=64'hff00000000000000;
    logic [2:0] phase;
    logic [63:0] saved;
    wire [15:0] requests,match,exits;
    wire [15:0][15:0] core_pc;
    wire [15:0][63:0] fetched;
    wire [63:0] word=phase==HEAD ? insn[0]:saved;
    wire [7:0][14:0] xy;
    wire [14:0] ra[0:7];
    wire [1023:0] din[0:7];
    for(genvar z=0;z<16;z=z+1) begin:vote
        assign pc[z]=phase==TAIL ? 16'd1:core_pc[z];
        assign exits[z]=insn[z]==EXIT_WORD;
        assign fetched[z]=phase==READY ? saved:phase==ACTIVE ? EXIT_WORD:insn[z];
        assign requests[z]=insn[z][63:56]==8'hd8;
        assign match[z]=insn[z]==word && words[z]==2 && pc[z]==0;
    end
    for(genvar p=0;p<8;p=p+1) begin:slice
        assign din[p]=read_data[p];
        assign read_index[p]=rd[p] ? ra[p]:xy[p];
    end
    wire [31:0] y=32'(word[47:38]),x=32'(word[31:22]),q=(32'(word[15:0])+15)/16;
    wire legal;
    wire [8:0] groups;
    npu_panel_bounds bounds(.clk,.descriptor(saved[55:0]),.blocks(shared_blocks),.ok(legal),.groups);
    wire request=rst_n && enable && phase==HEAD && |requests;
    wire bad=phase==REJECT;
    wire launch=phase==READY && enable && step && rst_n;
    always @(posedge clk) begin
        if(!rst_n) phase<=HEAD;
        else case(phase)
            HEAD: if(request) begin
                saved<=word;
                phase<=(&match) ? TAIL:REJECT;
            end
            TAIL: begin
                // Bounds stage one runs concurrently with the EXIT vote.
                wait_count<=5;
                phase<=enable && &exits ? BOUNDS:REJECT;
            end
            BOUNDS: begin
                if(!enable) phase<=REJECT;
                else if(wait_count==0) phase<=legal ? READY:REJECT;
                else wait_count<=wait_count-1'b1;
            end
            READY: if(!enable) phase<=REJECT;
                   else if(step) phase<=ACTIVE;
            ACTIVE: if(!enable && !done) phase<=REJECT;
            default: phase<=REJECT;
        endcase
    end
    // All cores accept D8 at PC0. The existing issue/PC logic holds
    // the subsequent EXIT until every issued result reaches the edge.
    // Minimize unused slots per axis. Prefer a shorter feedback path on
    // ties. A 6x6 burst exceeds both VLM and FIFO space, so keep its
    // column side at 4 or 5. Q=1 retains the paced 4x4 return schedule.
    // Y*X<=256 bounds each dimension. Precompute both comparisons at
    // elaboration so launch has no integer division on its critical path.
    // Address zero represents length 256, which needs no padding at 4.
    function automatic [255:0] preferred(input logic six);
        integer pad4,pad5,pad6;
        begin
            for(integer d=0;d<256;d=d+1) begin
                pad4=((d+3)/4)*4;
                pad5=((d+4)/5)*5;
                pad6=((d+5)/6)*6;
                preferred[d]=six ? pad6<pad4 && pad6<pad5 : pad5<pad4;
            end
        end
    endfunction
    localparam [255:0] FIVE=preferred(0), SIX=preferred(1);
    // Q=2 and a single four-group stripe are output limited. Starting
    // the first return at D=16 can beat a larger, denser panel.
    wire fixed_panel=q==1 || (q==2 && (y==4 || x==4));
    // Compare orientations at equal area. Over Y*X<=256 the only
    // profitable reversal turns two column panels into one. A 4x6
    // window holds five panels (20 rows), while 6x4 fits only two
    // complete double-column stripes (12 rows). verify_shape checks
    // this reduction against generic batch counting for every shape.
    wire transpose_panel=SIX[y[7:0]] && SIX[x[7:0]] && x<=6 && y>12 && y<=20;
    wire [2:0] rows=fixed_panel ? 3'd4:transpose_panel ? 3'd4:SIX[y[7:0]] ? 3'd6:FIVE[y[7:0]] ? 3'd5:3'd4;
    wire [2:0] cols=fixed_panel ? 3'd4:(rows!=6 && SIX[x[7:0]]) ? 3'd6:FIVE[x[7:0]] ? 3'd5:3'd4;
    wire [63:0] schedule={8'hd8,rows,cols,1'b0,bf16,word[47:0]};
    wire rejected,failed,unused_published;
    wire run=enable && ((phase==HEAD && !request) || launch || phase==ACTIVE);
    panel_array #(.COMPACT(1),.NATIVE(1),.HALF_RETURN(HALF_RETURN)) machine(
        .clk,.reset(!rst_n),.fire(step),.start(launch),.cmd(schedule),.native_groups(groups),
        .legacy(run),.legacy_bf(bf16),.words,.shared_blocks,.insn(fetched),.pc(core_pc),.issued,
        .legacy_done(done),.mesh_stall,.bank_conflict,.read_index(xy),.write_index,.read_data,.write_data,.we,
        .rd,.ra,.din,.wr,.wa,.dout,.busy,.reject(rejected),.fault(failed),
        .done(unused_published),.blocked,.issue,.zero_seed,.store,.retire,.slot,.dest,.occupancy);
    assign fault=bad || failed || rejected || (launch && !(&issued)) ||
                 (busy && (|issued || |we || !enable));
endmodule
