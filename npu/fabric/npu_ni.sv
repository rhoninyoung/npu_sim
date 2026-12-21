`timescale 1ns/1ps
// Four slots are owned by the controller until WAIT. Local and slice memory
// use independent 128-byte read/write ports for this transport experiment.
module npu_ni #(parameter logic [5:0] NODE=7) (
    input wire clk,rst_n,
    input wire submit,store,
    input wire [1:0] token,
    input wire [13:0] local_addr,
    input wire [15:0] shared_addr,
    output wire [3:0] dma_done,
    output wire rd_valid, input wire rd_ready, output wire [29:0] rd_packet,
    output wire tx_valid, input wire tx_ready, output wire [1056:0] tx_packet,
    input wire rx_valid, input wire [1056:0] rx_packet,
    input wire ack_valid, input wire [29:0] ack_packet,
    output wire [15:0] local_rd,local_wr,
    input wire [1023:0] local_in, output wire [1023:0] local_out,
    output wire local_we, output reg protocol_fault, output wire idle
);
    function automatic logic [5:0] slice(input logic [5:0] s);
        logic [2:0] id;
        begin
            id=s[2:0]^s[5:3];
            slice=(id[2] ? 6'd11 : 6'd6)+6*{4'b0,id[1:0]};
        end
    endfunction
    logic [3:0] queued,active,writes;
    logic [13:0] l [0:3];
    logic [15:0] s [0:3];
    logic [1:0] seq [0:3];
    logic [1:0] rd_start,tx_start;
    function automatic logic [1:0] select_slot(input logic [1:0] first, input logic [3:0] mask);
        logic [1:0] result;
        begin
            result=first;
            for (integer k=3;k>=0;k=k-1)
                if(mask[first+2'(k)]) result=first+2'(k);
            select_slot=result;
        end
    endfunction
    wire [3:0] reads=queued & ~writes;
    wire [3:0] pushes=queued & writes;
    wire [1:0] r=select_slot(rd_start,reads);
    wire [1:0] w=select_slot(tx_start,pushes);
    wire [1:0] ret=rx_packet[13:12], ack=ack_packet[13:12];
    assign rd_valid=|reads;
    assign rd_packet={s[r],r,NODE,slice(s[r][5:0])};
    assign tx_valid=|pushes;
    assign tx_packet={local_in,1'b1,seq[w],s[w],w,NODE,slice(s[w][5:0])};
    assign local_rd={l[w],seq[w]};
    assign local_wr={l[ret],seq[ret]};
    wire rx_ok=active[ret] && !writes[ret] && !queued[ret] &&
        rx_packet[32:0]=={1'b0,seq[ret],s[ret],ret,slice(s[ret][5:0]),NODE};
    wire ack_ok=active[ack] && writes[ack] && !queued[ack] &&
        ack_packet=={s[ack],ack,slice(s[ack][5:0]),NODE};
    assign idle=!(|active || |queued);
    assign local_we=rst_n && rx_valid && rx_ok;
    assign local_out=rx_packet[1056:33];
    assign dma_done=(local_we && seq[ret]==3 ? (4'b1<<ret) : 0)
                  | (rst_n && ack_valid && ack_ok ? (4'b1<<ack) : 0);
    always @(posedge clk) begin
        if (!rst_n) begin
            queued<=0;
            active<=0;
            writes<=0;
            rd_start<=0;
            tx_start<=0;
            protocol_fault<=0;
        end else begin
            if ((submit && active[token]) || (rx_valid && !rx_ok) ||
                (ack_valid && !ack_ok)) protocol_fault<=1;
            if (submit && !active[token]) begin
                queued[token]<=1;
                active[token]<=1;
                writes[token]<=store;
                seq[token]<=0;
                s[token]<=shared_addr;
                l[token]<=local_addr;
            end
            if (rd_valid) begin
                rd_start<=rd_ready ? r+1'b1 : r;
                if (rd_ready) queued[r]<=0;
            end
            if (tx_valid) begin
                tx_start<=tx_ready && seq[w]==3 ? w+1'b1 : w;
                if (tx_ready) begin
                    seq[w]<=seq[w]+1'b1;
                    if (seq[w]==3) queued[w]<=0;
                end
            end
            if (local_we) begin
                seq[ret]<=seq[ret]+1'b1;
                if (seq[ret]==3) active[ret]<=0;
            end
            if (ack_valid && ack_ok) active[ack]<=0;
        end
    end
endmodule
