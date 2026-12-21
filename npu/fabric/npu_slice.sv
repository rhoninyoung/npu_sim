`timescale 1ns/1ps
// Slice controller, single read burst, independent incoming write stream.
// The final write beat must reserve the one-entry response slot.
module npu_slice #(parameter logic [5:0] NODE=6) (
    input wire clk,rst_n,
    input wire rd_valid,output wire rd_ready,input wire [29:0] rd_packet,
    output wire tx_valid,input wire tx_ready,output wire [1056:0] tx_packet,
    input wire rx_valid,output wire rx_ready,input wire [1056:0] rx_packet,
    output reg ack_valid,input wire ack_ready,output reg [29:0] ack_packet,
    output wire [14:0] read_index,write_index,
    input wire [1023:0] read_data,output wire [1023:0] write_data,
    output wire we, output reg protocol_fault, output wire idle
);
    reg pending;
    reg [23:0] request;
    reg [1:0] beat;
    assign rd_ready=!pending;
    assign read_index={request[23:11],beat};
    assign tx_valid=pending;
    assign tx_packet={read_data,1'b0,beat,request[23:6],NODE,request[5:0]};
    wire final_beat=rx_packet[31:30]==3;
    assign rx_ready=!final_beat || !ack_valid || ack_ready;
    // One progress counter and line number per source/token, independent of
    // interleaving. Decode only the 4 by 4 interior coordinates.
    function automatic logic core_id(input logic [5:0] t);
        core_id=t>=7 && t<=28 && t%6!=0 && t%6!=5;
    endfunction
    function automatic logic right_slice(input logic [5:0] s);
        logic [2:0] id;
        begin
            id=s[2:0]^s[5:3];
            right_slice=NODE==(id[2] ? 6'd11 : 6'd6)+6*{4'b0,id[1:0]};
        end
    endfunction
    wire [5:0] src=rx_packet[11:6];
    wire [5:0] slot={2'(int'(src)/6-1),2'(int'(src)%6-1),rx_packet[13:12]};
    logic [63:0] open_burst;
    reg [1:0] next_beat [0:63];
    reg [15:0] block_addr [0:63];
    wire rd_ok=core_id(rd_packet[11:6]) && rd_packet[5:0]==NODE && right_slice(rd_packet[19:14]);
    wire seq_ok=open_burst[slot] ? next_beat[slot]==rx_packet[31:30] &&
                block_addr[slot]==rx_packet[29:14] : rx_packet[31:30]==0;
    wire rx_ok=rx_packet[32] && rx_packet[5:0]==NODE && core_id(src) &&
               right_slice(rx_packet[19:14]) && seq_ok;
    assign idle=!pending && !ack_valid && !(|open_burst);
    assign we=rst_n && rx_valid && rx_ready && rx_ok;
    assign write_index={rx_packet[29:17],rx_packet[31:30]};
    assign write_data=rx_packet[1056:33];
    always @(posedge clk) begin
        if (!rst_n) begin
            open_burst<=0;
            pending<=0;
            protocol_fault<=0;
            ack_valid<=0;
            beat<=0;
        end else begin
            if ((rd_valid && !rd_ok) || (rx_valid && !rx_ok)) protocol_fault<=1;
            if (we) begin
                open_burst[slot]<=!final_beat;
                next_beat[slot]<=rx_packet[31:30]+1'b1;
                block_addr[slot]<=rx_packet[29:14];
            end
            if (rd_valid && rd_ready && rd_ok) begin
                pending<=1;
                request<=rd_packet[29:6];
                beat<=0;
            end
            if (tx_valid && tx_ready) begin
                beat<=beat+1'b1;
                if (beat==3) pending<=0;
            end
            if (ack_valid && ack_ready) ack_valid<=0;
            if (we && final_beat) begin
                ack_valid<=1;
                ack_packet<={rx_packet[29:12],NODE,rx_packet[11:6]};
            end
        end
    end
endmodule
