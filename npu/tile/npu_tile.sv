`timescale 1ns/1ps
// One concrete compute+transport path. Native builds also include vector and Q56 dispatch.
module npu_tile #(parameter logic [5:0] NODE=7, parameter integer BLOCKS=64, parameter bit COLLECTIVE=0, REFERENCE=0) (
    input wire clk,rst_n,enable,bf16,cancel,
    input wire [16:0] words,shared_blocks,
    input wire [63:0] imem_word,
    output wire [15:0] pc,
    output wire halted,fault,issue,idle,conflict,
    output wire [63:0] decoded,
    output wire [19:0] seq,
    output wire rd_valid,input wire rd_ready,output wire [29:0] rd_packet,
    output wire tx_valid,input wire tx_ready,output wire [1056:0] tx_packet,
    input wire rx_valid,output wire rx_ready,input wire [1056:0] rx_packet,
    input wire ack_valid,input wire [29:0] ack_packet,
    input wire panel,step,inject,clear_sum,
    input wire ring_read,ring_write,
    input wire [3:0] ring_addr,
    input wire [4095:0] panel_a,panel_b,
    input wire [8191:0] partial_in,
    output wire [8191:0] partial_out,
    output wire [4095:0] packed_out,
    output wire retired,
    output wire [2:0] spm_fire
);
    wire [2:0] valid,store,ready;
    wire [2:0][17:0] addr;
    wire [2:0][255:0] wdata,rdata;
    wire [255:0] unused_write_port_read_data=rdata[1];
    wire [3:0] done,net_done;
    wire compute_fault,storage_fault,network_fault,network_idle;
    assign fault=compute_fault || storage_fault || network_fault;
    assign spm_fire=valid & ready;
    npu_compute #(.COLLECTIVE(COLLECTIVE),.REFERENCE(REFERENCE)) compute(.clk,.rst_n,.enable,.bf16,.cancel,.words,.shared_blocks,.imem_word,.pc,
        .halted,.fault(compute_fault),.issue,.decoded,.seq,.dma_done(done),
        .panel,.step,.inject,.clear_sum,.ring_read,.ring_write,.ring_addr,.panel_a,.panel_b,.partial_in,.partial_out,.packed_out,.retired,
        .mem_valid(valid[0]),.mem_store(store[0]),.mem_addr(addr[0]),.mem_wdata(wdata[0]),
        .mem_ready(ready[0]),.mem_rdata(rdata[0]));
    npu_local #(.BLOCKS(BLOCKS)) local_spm(.clk,.rst_n,.valid,.store,.addr,.wdata,.ready,.rdata,
        .conflict,.fault(storage_fault));

    // Data from a read burst is written in four 32-byte subbeats. The last
    // local write, not arrival at the NI, completes the architectural token.
    reg inflight,packed_valid;
    reg [15:0] write_base;
    reg [1:0] write_quarter,read_quarter;
    reg [1023:0] pack_buffer,unpack_buffer;
    reg [3:0] delayed;
    wire [15:0] local_rd,local_wr;
    wire [1023:0] local_out;
    wire local_we,send;
    wire [3:0] read_done=local_we && rx_packet[31:30]==3 ? (4'b1<<rx_packet[13:12]) : 4'b0;
    assign rx_ready=!inflight;
    assign valid[1]=inflight;
    assign store[1]=1;
    assign addr[1]={write_base,write_quarter};
    assign wdata[1]=unpack_buffer[write_quarter*256+:256];
    assign done=(net_done & ~read_done) |
                (spm_fire[1] && write_quarter==3 ? delayed : 4'b0);
    // Backpressure freezes NI's currently selected write token through packing.
    assign valid[2]=send && !packed_valid;
    assign store[2]=0;
    assign addr[2]={local_rd,read_quarter};
    assign wdata[2]=0;
    assign tx_valid=send && packed_valid;
    assign idle=network_idle && !inflight && !packed_valid && !(|valid);
    wire submit=issue && (decoded[63:56]==1 || decoded[63:56]==2);
    npu_ni #(.NODE(NODE)) ni(.clk,.rst_n,.submit,.store(decoded[63:56]==2),.token(decoded[49:48]),
        .local_addr(decoded[29:16]),.shared_addr(decoded[15:0]),.dma_done(net_done),
        .rd_valid,.rd_ready,.rd_packet,.tx_valid(send),.tx_ready(tx_ready && packed_valid),.tx_packet,
        .rx_valid(rx_valid && rx_ready),.rx_packet,.ack_valid,.ack_packet,.local_rd,.local_wr,
        .local_in(pack_buffer),.local_out,.local_we,.protocol_fault(network_fault),.idle(network_idle));
    always @(posedge clk) begin
        if (!rst_n) begin
            inflight<=0;
            packed_valid<=0;
            read_quarter<=0;
            write_quarter<=0;
            delayed<=0;
        end else begin
            if (local_we) begin
                inflight<=1;
                write_base<=local_wr;
                unpack_buffer<=local_out;
                delayed<=read_done;
            end
            if (spm_fire[1]) begin
                write_quarter<=write_quarter+1'b1;
                if (write_quarter==3) begin
                    inflight<=0;
                    delayed<=0;
                end
            end
            if (spm_fire[2]) begin
                pack_buffer[read_quarter*256+:256]<=rdata[2];
                read_quarter<=read_quarter+1'b1;
                if (read_quarter==3) packed_valid<=1;
            end
            if (tx_valid && tx_ready) packed_valid<=0;
        end
    end
endmodule
