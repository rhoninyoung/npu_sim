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
    localparam int X=NODE%6,Y=NODE/6;
    function automatic logic [2:0] port_for(input logic [5:0] id);
        integer x,y;
        begin
            x=int'(id)%6; y=int'(id)/6;
            port_for=x<X ? 1 : x>X ? 2 : y<Y ? 3 : y>Y ? 4 : 0;
        end
    endfunction
    reg [W-1:0] head [0:4], tail [0:4];
    reg [1:0] count [0:4];
    reg [2:0] start [0:4];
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
        reg [4:0] selected;
        reg [2:0] winner;
        integer i;
        // Start the search at the current grant on backpressure. New contenders
        // cannot take the output until this beat is accepted.
        always @* begin
            selected=0;
            winner=0;
            for (integer n=0;n<5;n=n+1) begin
                i=int'(start[p])+n;
                if (i>=5) i=i-5;
                if (selected==0 && count[i]!=0 && dest[i]==p) begin
                    selected[i]=1'b1;
                    winner=i[2:0];
                end
            end
        end
        assign grant[p]=rst_n ? selected : 0;
        assign ov[p]=rst_n && |selected;
        assign data_o[p]=head[winner];
        always @(posedge clk) begin
            if (!rst_n) start[p]<=0;
            else if (ov[p]) start[p]<=downstream[p] ? (winner==4 ? 0 : winner+1'b1) : winner;
        end
    end
endmodule
