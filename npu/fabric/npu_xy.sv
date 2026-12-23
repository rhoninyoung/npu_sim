`timescale 1ns/1ps
// Single beat ready/valid unicast plane. Ports local, west, east, north, south.
// Two entries break combinational credit paths. A stalled grant stays selected.
module npu_xy #(parameter int NODE=0, W=1052) (
    input wire clk, rst_n,
    input wire [4:0] iv, output wire [4:0] ir,
    input wire [W-1:0] data_i [0:4],
    output wire [4:0] ov, input wire [4:0] downstream,
    output wire [W-1:0] data_o [0:4], output wire empty
);
    localparam int X=NODE%6;
    function automatic logic [2:0] port_for(input logic [5:0] id);
        logic [5:0] x;
        begin
            // IDs run left to right. In our column their order is the row order.
            x=id % 6'd6;
            port_for=int'(x)<X ? 1 : int'(x)>X ? 2 :
                     int'(id)<NODE ? 3 : int'(id)>NODE ? 4 : 0;
        end
    endfunction
    reg [W-1:0] head [0:4], tail [0:4];
    reg [1:0] count [0:4];
    wire [2:0] dest [0:4];
    wire [4:0] grant [0:4];
    assign empty=!(|{count[0],count[1],count[2],count[3],count[4]});
    for (genvar p=0;p<5;p++) begin : ports
        assign dest[p]=port_for(head[p][5:0]);
        assign ir[p]=rst_n && count[p]!=2;
        wire push=iv[p] && ir[p];
        wire pop=|(downstream & {grant[4][p],grant[3][p],grant[2][p],grant[1][p],grant[0][p]});
        always @(posedge clk) begin
            if (!rst_n) count[p]<=0;
            else begin
                case ({push,pop})
                    2'b10: count[p]<=count[p]+1'b1;
                    2'b01: count[p]<=count[p]-1'b1;
                    default: count[p]<=count[p];
                endcase
                if (pop && count[p]==2) head[p]<=tail[p];
                if (push) begin
                    if (count[p]==0 || pop) head[p]<=data_i[p];
                    else tail[p]<=data_i[p];
                end
            end
        end
        // The one-hot pointer includes the first eligible input. Try the
        // suffix first, then wrap. Isolate the lowest set bit in either case.
        reg [4:0] start;
        wire [4:0] requests;
        for (genvar i=0;i<5;i++) begin : inputs
            assign requests[i]=count[i]!=0 && dest[i]==p;
        end
        wire [4:0] suffix=requests & ~(start-5'd1);
        wire [4:0] candidates=|suffix ? suffix : requests;
        wire [4:0] selected=candidates & -candidates;
        assign grant[p]=rst_n ? selected : 0;
        assign ov[p]=rst_n && |requests;

        // Select the payload directly with the grant. A blocked output
        // reselects the same head even if a higher priority request arrives.
        reg [W-1:0] payload;
        always @* begin
            payload='0;
            for (integer i=0;i<5;i++) payload=payload | (head[i] & {W{selected[i]}});
        end
        assign data_o[p]=payload;
        always @(posedge clk) begin
            if (!rst_n) start<=5'b00001;
            else if (ov[p]) start<=downstream[p] ? {selected[3:0],selected[4]} : selected;
        end
    end
endmodule
