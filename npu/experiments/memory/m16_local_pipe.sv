`timescale 1ns/1ps
// Same 16 single-port banks as the baseline. Each reader has two response credits.
// No combinational rsp_ready -> req_ready path. The bank result may bypass
// the two holding registers or be saved when the consumer stalls.
module m16_local_pipe #(parameter integer BLOCKS=64) (
    input wire clk, rst_n,
    input wire [2:0] valid, store,
    input wire [2:0][17:0] addr,
    input wire [2:0][255:0] wdata,
    output wire [2:0] ready,
    output wire [2:0] rsp_valid,
    input wire [2:0] rsp_ready,
    output wire [2:0][17:0] rsp_addr,
    output wire [2:0][255:0] rdata,
    output wire conflict, fault
);
    localparam integer AW = BLOCKS>1 ? $clog2(BLOCKS) : 1;
    if (BLOCKS<1 || BLOCKS>16384) begin : invalid_size
        initial $fatal(1,"invalid local block count");
    end
    wire [2:0] eligible, invalid;
    wire [2:0][15:0] granted;
    wire [15:0] clashes;
    wire [255:0] bank_out [0:15];
    assign fault = |invalid;
    assign conflict = |clashes;

    for (genvar p=0; p<3; p=p+1) begin : channel
        reg front_valid, back_valid, flight;
        reg [273:0] front, back;
        reg [17:0] flight_addr;
        wire [273:0] arriving = {flight_addr, bank_out[flight_addr[3:0]]};
        // Invariant: back_valid implies front_valid and !flight. Count includes
        // the registered SRAM response, even before it moves to holding flops.
        wire full = back_valid || (front_valid && flight);
        if (BLOCKS==16384) begin : full_size
            assign invalid[p] = 1'b0;
        end else begin : bounded
            assign invalid[p] = rst_n && valid[p] && addr[p][17:4] >= BLOCKS[13:0];
        end
        assign eligible[p] = rst_n && valid[p] && !invalid[p] && (store[p] || !full);
        assign ready[p] = |granted[p];
        assign rsp_valid[p] = rst_n && (front_valid || flight);
        assign {rsp_addr[p],rdata[p]} = front_valid ? front : arriving;
        wire pop = rsp_valid[p] && rsp_ready[p];
        always @(posedge clk) begin
            if (!rst_n) begin
                front_valid <= 0;
                back_valid <= 0;
                flight <= 0;
                flight_addr <= 0;
            end else begin
                flight <= ready[p] && !store[p];
                if (ready[p] && !store[p]) flight_addr <= addr[p];
                if (front_valid) begin
                    if (pop) begin
                        front_valid <= back_valid || flight;
                        front <= back_valid ? back : arriving;
                        back_valid <= 0;
                    end else if (flight) begin
                        back <= arriving;
                        back_valid <= 1;
                    end
                end else if (flight && !pop) begin
                    front <= arriving;
                    front_valid <= 1;
                end
            end
        end
    end

    for (genvar b=0; b<16; b=b+1) begin : bank
        reg [1:0] first;
        wire [2:0] req;
        reg [2:0] win;
        for (genvar p=0; p<3; p=p+1) begin : route
            assign req[p] = eligible[p] && addr[p][3:0]==b[3:0];
            assign granted[p][b] = win[p];
        end
        always @* begin
            case (first)
                2'd1: win=req[1]?3'b010:req[2]?3'b100:req[0]?3'b001:0;
                2'd2: win=req[2]?3'b100:req[0]?3'b001:req[1]?3'b010:0;
                default: win=req[0]?3'b001:req[1]?3'b010:req[2]?3'b100:0;
            endcase
        end
        assign clashes[b]=(req[0]&&req[1]) || (req[1]&&req[2]) || (req[0]&&req[2]);
        wire [AW-1:0] row = win[0]?addr[0][4+:AW]:win[1]?addr[1][4+:AW]:addr[2][4+:AW];
        wire [255:0] data = win[0]?wdata[0]:win[1]?wdata[1]:wdata[2];
        reg [255:0] memory [0:BLOCKS-1];
        reg [255:0] q;
        assign bank_out[b]=q;
        always @(posedge clk) begin
            if (!rst_n) first<=0;
            else if (|win) begin
                first<=win[0]?2'd1:win[1]?2'd2:2'd0;
                if (|(win & store)) memory[row]<=data;
                else q<=memory[row];
            end
        end
    end
endmodule
