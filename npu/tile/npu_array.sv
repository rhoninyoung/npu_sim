`timescale 1ns/1ps
// GEMM subsystem. External host keeps enable, dtype and immutable ROMs stable
// from reset release until all active cores halt and transport is empty.
module npu_array #(
    parameter integer CORES=16,
    parameter integer LOCAL_BLOCKS=64,
    parameter bit COLLECTIVE=0, REFERENCE=0
) (
    input wire clk,rst_n,enable,bf16,
    input wire [16:0] shared_blocks,
    input wire [CORES-1:0][16:0] words,
    input wire [CORES-1:0][63:0] insn,
    output wire [CORES-1:0][15:0] pc,
    output wire [CORES-1:0][19:0] seq,
    output wire [CORES-1:0][63:0] decoded,
    output wire [CORES-1:0] issue,halted,conflict,
    output wire [CORES-1:0][2:0] spm_fire,
    output wire [7:0][14:0] read_index,write_index,
    input wire [7:0][1023:0] read_data,
    output wire [7:0][1023:0] write_data,
    output wire [7:0] we,
    input wire panel,step,inject,clear_sum,
    input wire ring_read,ring_write,
    input wire [3:0] ring_addr,
    input wire [4095:0] panel_a[0:CORES-1],panel_b[0:CORES-1],
    input wire [8191:0] partial_in[0:CORES-1],
    output wire [8191:0] partial_out[0:CORES-1],
    output wire [4095:0] packed_out[0:CORES-1],
    output wire [CORES-1:0] retired,
    output wire fault,idle,done,mesh_stall,
    output wire [35:0] read_fire,data_fire,ack_fire
);
    wire [35:0] read_in,read_ready,read_out,read_accept;
    wire [35:0] df_in,df_ready,df_out,df_accept;
    wire [35:0] ack_in,ack_ready,ack_out,ack_accept;
    wire [29:0] ri [0:35],ro [0:35],ai[0:35],ao[0:35];
    wire [1056:0] di[0:35],dout[0:35];
    wire [35:0] faults,idle_ep;
    wire idle_rd,idle_tx,idle_ack;
    // Boundary ports have no traffic sources. Preserve the complete mesh interface.
    wire unused_boundary_ready = ^{read_ready,df_ready,ack_ready};
    assign idle=(&idle_ep) && idle_rd && idle_tx && idle_ack;
    // The first fault cancels same-edge peer issue and publication.
    // Discard the failed image. Only reset may release the kill latch,
    // clearing the NI queues, write masks and all pending local state.
    logic aborted;
    wire [7:0] slice_we;
    always @(posedge clk) begin
        if(!rst_n) aborted<=0;
        else if(|faults) aborted<=1;
    end
    assign fault=aborted || |faults;
    assign we=fault ? 0:slice_we;
    assign done=enable && (&halted) && idle && !fault;
    assign mesh_stall=|(read_in & ~read_ready) || |(df_in & ~df_ready) ||
                      |(ack_in & ~ack_ready) || |(df_out & ~df_accept);
    assign read_fire=read_out & read_accept;
    assign data_fire=df_out & df_accept;
    assign ack_fire=ack_out & ack_accept;
    npu_df #(.W(30)) requests(clk,rst_n,read_in,read_ready,ri,read_out,read_accept,ro,idle_rd);
    npu_df #(.W(1057)) payload(clk,rst_n,df_in,df_ready,di,df_out,df_accept,dout,idle_tx);
    npu_df #(.W(30)) responses(clk,rst_n,ack_in,ack_ready,ai,ack_out,ack_accept,ao,idle_ack);
    for (genvar t=0;t<36;t=t+1) begin : tiles
        localparam integer X=t%6,Y=t/6,C=(Y-1)*4+X-1;
        if(Y>0 && Y<5 && X>0 && X<5 && C<CORES) begin : core
            assign ack_in[t]=0;
            assign ai[t]=0;
            assign read_accept[t]=0;
            assign ack_accept[t]=1;
            npu_tile #(.NODE(t),.BLOCKS(LOCAL_BLOCKS),.COLLECTIVE(COLLECTIVE),.REFERENCE(REFERENCE)) tile(
                .clk,.rst_n,.cancel(fault),.enable(enable && (!panel || COLLECTIVE)),.bf16,.words(words[C]),.shared_blocks,.imem_word(insn[C]),
                .panel,.step,.inject,.clear_sum,.ring_read,.ring_write,.ring_addr,.panel_a(panel_a[C]),.panel_b(panel_b[C]),
                .partial_in(partial_in[C]),.partial_out(partial_out[C]),
                .packed_out(packed_out[C]),.retired(retired[C]),
                .pc(pc[C]),.seq(seq[C]),.issue(issue[C]),.halted(halted[C]),.decoded(decoded[C]),
                .fault(faults[t]),.idle(idle_ep[t]),.conflict(conflict[C]),.spm_fire(spm_fire[C]),
                .rd_valid(read_in[t]),.rd_ready(read_ready[t]),.rd_packet(ri[t]),
                .tx_valid(df_in[t]),.tx_ready(df_ready[t]),.tx_packet(di[t]),
                .rx_valid(df_out[t]),.rx_ready(df_accept[t]),.rx_packet(dout[t]),
                .ack_valid(ack_out[t]),.ack_packet(ao[t]));
        end else if(Y>0 && Y<5 && (X==0 || X==5)) begin : slice
            localparam integer S=(X==0 ? 0 : 4)+Y-1;
            assign read_in[t]=0;
            assign ri[t]=0;
            assign ack_accept[t]=0;
            npu_slice #(.NODE(t)) slice_ctrl(
                .clk,.rst_n,.rd_valid(read_out[t]),.rd_ready(read_accept[t]),.rd_packet(ro[t]),
                .tx_valid(df_in[t]),.tx_ready(df_ready[t]),.tx_packet(di[t]),
                .rx_valid(df_out[t]),.rx_ready(df_accept[t]),.rx_packet(dout[t]),
                .ack_valid(ack_in[t]),.ack_ready(ack_ready[t]),.ack_packet(ai[t]),
                .read_index(read_index[S]),.write_index(write_index[S]),.read_data(read_data[S]),
                .write_data(write_data[S]),.we(slice_we[S]),.protocol_fault(faults[t]),.idle(idle_ep[t]));
        end else begin : boundary
            assign read_in[t]=0;
            assign ri[t]=0;
            assign read_accept[t]=0;
            assign ack_in[t]=0;
            assign ai[t]=0;
            assign ack_accept[t]=0;
            assign df_in[t]=0;
            assign di[t]=0;
            assign df_accept[t]=0;
            assign faults[t]=0;
            assign idle_ep[t]=1;
        end
    end
endmodule
