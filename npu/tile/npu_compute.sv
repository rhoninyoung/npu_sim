`timescale 1ns/1ps
// In-order NPU core with a 16-slice, II=1 matrix pipe. External NI consumes accepted DMA commands.
// The memory port addresses one 32 B row of a 16 x 16 16-bit tile per handshake.
module npu_compute #(parameter bit COLLECTIVE=0, REFERENCE=0) (
    input wire clk,rst_n,enable,cancel,
    input wire [16:0] words,shared_blocks,
    input wire [63:0] imem_word,
    output wire [15:0] pc,
    output wire halted,fault,issue,
    output wire [63:0] decoded,
    output wire [19:0] seq,
    input wire [3:0] dma_done,
    output wire mem_valid,mem_store,
    output wire [17:0] mem_addr,
    output wire [255:0] mem_wdata,
    input wire mem_ready,
    input wire [255:0] mem_rdata,
    input wire panel,step,inject,clear_sum,
    input wire ring_read,ring_write,
    input wire [3:0] ring_addr,
    input wire [4095:0] panel_a,panel_b,
    input wire [8191:0] partial_in,
    output wire [8191:0] partial_out,
    output wire [4095:0] packed_out,
    output wire retired,
    input wire bf16
);
    import npu_fp::*;
    localparam [2:0] IDLE=0, LOAD=1, STORE=2, VECTOR=3;
    reg [2:0] state;
    reg failed,mode;
    reg [3:0] dst,beat;
    reg [13:0] block_addr;
    reg [8191:0] vlm[0:15],acc[0:7];
    reg [8191:0] saved_acc;
    reg [7679:0] load_rows;

    wire [3:0] cause,unused_busy,unused_complete;
    wire valid,unused_wait,unused_operand;
    wire [7:0] op=decoded[63:56];
    wire [3:0] vd=decoded[51:48],va=decoded[43:40],vb=decoded[35:32];
    wire vector_op=op[7:4]==4'h3;
    wire vector_ready,vector_valid,vector_illegal;
    wire [3:0] vector_dst;
    wire [8191:0] vector_data;
    wire supported=op==1 || op==2 || op==3 || op==16 || op==17 ||
                   op==32 || op==33 || op==64 || op==255 ||
                   (COLLECTIVE && (op==18 || op==34 || op==35 || vector_op)) ||
                   (COLLECTIVE && op==216 && pc==0 && words==2);
    wire run=rst_n && enable;
    wire fetch=state==IDLE && !failed && !panel;
    wire result_valid,result_bf16;
    wire bad_result=result_valid && result_bf16!=bf16;
    wire bad_vector=vector_valid && (vector_illegal || vector_dst!=dst || state!=VECTOR);
    assign fault=run && (failed || |cause || (fetch && !halted && !supported) ||
                          bad_result || bad_vector);
    // One ACC write port. An unrelated matrix retirement wins over V2ACC.
    wire ready=fetch && !(op==35 && result_valid) && (!vector_op || vector_ready);

    // Local transfers block fetch. Matrices retire strictly in issue order,
    // so a zero-seeded overwrite never needs the preceding value. Consumers
    // and EXIT still wait for the youngest writer, including repeated tags.
    wire [7:0] pending;
    wire [7:0] hazards=op==32 ? 8'd0 : pending;
    wire [2:0] wb_dst;
    wire [8191:0] result;
    wire [8191:0] seed=result_valid && wb_dst==vd[2:0] ? result : acc[vd[2:0]];
    npu_core_ctrl #(.COLLECTIVE(COLLECTIVE)) ctrl(
        .clk,.rst_n,.enable,.cancel(fault || cancel),.words,.shared_blocks,
        .imem_valid(fetch),.imem_word,.dma_done,.v_pending(16'd0),.acc_pending(hazards),
        .sink_ready(ready),.pc,.seq,.halted,.busy(unused_busy),.complete(unused_complete),
        .decoded,.issue_valid(valid),.wait_stall(unused_wait),
        .operand_stall(unused_operand),.cause
    );
    assign issue=valid && ready;

    // Do not build a combinational path from NI completion to port request.
    assign mem_valid=run && !failed && (state==LOAD || state==STORE);
    assign mem_store=state==STORE;
    assign mem_addr={block_addr,beat};
    wire [511:0] store_row=saved_acc[{beat,9'b0}+:512];
    wire [511:0] load_row;
    for (genvar g=0;g<16;g=g+1) begin : lanes
        assign load_row[32*g+:32]=widen(mode,mem_rdata[16*g+:16]);
        assign mem_wdata[16*g+:16]=narrow(mode,store_row[32*g+:32]);
    end

    wire unused_ready;
    // Panel mode owns the same 16 K slices exclusively. The ordinary
    // controller is disabled and no architectural ACC slot is modified.
    // PC0 collective owns the otherwise idle VLM until EXIT. Share its
    // first read port and the LOAD write port. The step samples the old
    // FP32 tile before replacing it, including on a ring wrap.
    wire use_ring=COLLECTIVE && panel && ring_read;
    wire [8191:0] first=vlm[use_ring ? ring_addr:op==18 ? vd:va];
    wire [8191:0] second=vlm[vb];
    wire [8191:0] from_acc=result_valid && wb_dst==va[2:0] ? result:acc[va[2:0]];
    if(COLLECTIVE) begin:integrated
        // One in-order vector slot per core. Its operands are captured at
        // issue. DMA and older matrix operations can complete concurrently.
        npu_exp_dispatch vec(.clk,.rst_n(rst_n && enable),.in_bf16(bf16),
            .in_valid(issue && vector_op),.in_ready(vector_ready),.in_word(decoded),
            .in_a(first),.in_b(second),.out_valid(vector_valid),.out_ready(1'b1),
            .out_illegal(vector_illegal),.out_dst(vector_dst),.out_data(vector_data));
    end else begin:matrix_only
        assign vector_ready=0;
        assign vector_valid=0;
        assign vector_illegal=0;
        assign vector_dst=0;
        assign vector_data=0;
    end
    wire load_last=run && !fault && state==LOAD && mem_ready && beat==15;
    wire save_partial=use_ring && ring_write && step && result_valid;
    always @(posedge clk) begin
        if (save_partial) vlm[ring_addr]<=result;
        else if (load_last) vlm[dst]<={load_row,load_rows};
        else if (vector_valid && !fault && !cancel) vlm[dst]<=vector_data;
        else if (issue && op==34) vlm[vd]<=from_acc;
    end
    assign partial_out=result;
    assign retired=result_valid && !cancel;
    npu_fp_tile #(.REFERENCE(REFERENCE)) matrix(
        .clk,.rst_n(rst_n && (panel || (run && !failed))),
        .advance(!panel || step),.packed16(panel),
        .in_valid(panel ? inject : issue && (op==32 || op==33)),.in_ready(unused_ready),
        .in_bf16(bf16),.in_zero(panel ? clear_sum : op==32),.in_dst(panel ? 3'd0 : vd[2:0]),
        .in_a(panel ? {4096'd0,panel_a} : first),.in_b(panel ? {4096'd0,panel_b} : second),
        .in_acc(panel ? (use_ring ? first:partial_in) : seed),
        .out_valid(result_valid),.out_ready(1'b1),.out_bf16(result_bf16),
        .out_acc(result),.out_store(packed_out),.out_dst(wb_dst),.pending
    );

    always @(posedge clk) begin
        if (!panel && result_valid && !fault && !cancel) acc[wb_dst]<=result;
        else if (issue && op==35) acc[vd[2:0]]<=first;
    end

    always @(posedge clk) begin
        if (!run) begin
            state<=IDLE;
            failed<=0;
            beat<=0;
            block_addr<=0;
            dst<=0;
            mode<=0;
        end else if (fault) begin
            failed<=1;
        end else case (state)
            IDLE: if (issue) begin
                beat<=0;
                mode<=bf16;
                dst<=vd;
                block_addr<=decoded[29:16];
                case (op)
                    16: state<=LOAD;
                    17,18: begin saved_acc<=op==18 ? first:seed; state<=STORE; end
                    default: state<=vector_op ? VECTOR:IDLE; // matrix, external DMA or controller command
                endcase
            end
            VECTOR: if (vector_valid) state<=IDLE;
            LOAD: if (mem_valid && mem_ready) begin
                if (beat==15) begin
                    state<=IDLE;
                end else begin
                    load_rows<={load_row,load_rows[7679:512]};
                    beat<=beat+1'b1;
                end
            end
            STORE: if (mem_valid && mem_ready) begin
                if (beat==15) state<=IDLE;
                else beat<=beat+1'b1;
            end
            default: failed<=1;
        endcase
    end
endmodule
