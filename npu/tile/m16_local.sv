`timescale 1ns/1ps
// Three blocking clients. Addresses name 32-byte beats inside 512-byte blocks.
// A read owns the request through its response handshake one cycle after grant.
module m16_local #(parameter integer BLOCKS=64) (
    input  wire clk, rst_n,
    input  wire [2:0] valid, store,
    input  wire [2:0][17:0] addr,
    input  wire [2:0][255:0] wdata,
    output wire [2:0] ready,
    output wire [2:0][255:0] rdata,
    output wire conflict, fault
);
    localparam integer ROW_W = BLOCKS > 1 ? $clog2(BLOCKS) : 1;
    if (BLOCKS < 1 || BLOCKS > 16384) begin : bad_size
        initial $fatal(1, "BLOCKS must be 1..16384");
    end

    function automatic [2:0] choose(input [2:0] req, input [1:0] first);
        case (first)
            2'd1: choose = req[1] ? 3'b010 : req[2] ? 3'b100 : req[0] ? 3'b001 : 3'b000;
            2'd2: choose = req[2] ? 3'b100 : req[0] ? 3'b001 : req[1] ? 3'b010 : 3'b000;
            default: choose = req[0] ? 3'b001 : req[1] ? 3'b010 : req[2] ? 3'b100 : 3'b000;
        endcase
    endfunction

    wire [2:0] bad, request;
    wire [2:0][15:0] granted;
    wire [15:0] clashes;
    wire [255:0] responses [0:15];
    reg [2:0] pending;
    assign fault = |bad;
    assign conflict = |clashes;

    for (genvar p=0; p<3; p=p+1) begin : client
        if (BLOCKS == 16384) begin : full_size
            assign bad[p] = 1'b0;
        end else begin : bounded
            assign bad[p] = rst_n && valid[p] && addr[p][17:4] >= BLOCKS[13:0];
        end
        wire issued = |granted[p];
        reg [3:0] response_bank;
        assign request[p] = rst_n && valid[p] && !bad[p] && !pending[p];
        assign ready[p] = rst_n && valid[p] && !bad[p] &&
                          (pending[p] || (store[p] && issued));
        assign rdata[p] = pending[p] ? responses[response_bank] : 256'b0;
        always @(posedge clk) begin
            if (!rst_n) begin
                pending[p] <= 1'b0;
                response_bank <= 4'd0;
            end else if (issued && !store[p]) begin
                pending[p] <= 1'b1;
                response_bank <= addr[p][3:0];
            end else if (ready[p]) begin
                pending[p] <= 1'b0;
            end
        end
    end

    for (genvar b=0; b<16; b=b+1) begin : bank
        reg [1:0] first;
        wire [2:0] req;
        wire [2:0] winner = choose(req, first);
        for (genvar p=0; p<3; p=p+1) begin : route
            assign req[p] = request[p] && (addr[p][3:0] == b[3:0]);
            assign granted[p][b] = winner[p];
        end
        assign clashes[b] = (req[0] && req[1]) || (req[1] && req[2]) || (req[0] && req[2]);

        wire write_en = |(winner & store);
        wire [ROW_W-1:0] row = winner[0] ? addr[0][4 +: ROW_W] :
                               winner[1] ? addr[1][4 +: ROW_W] : addr[2][4 +: ROW_W];
        wire [255:0] payload = winner[0] ? wdata[0] : winner[1] ? wdata[1] : wdata[2];
        reg [255:0] mem [0:BLOCKS-1];
        reg [255:0] response;
        assign responses[b] = response;
        // One physical operation per bank per rising edge. Data arrays have no
        // reset. The launch owner must initialize locations before reading them.
        always @(posedge clk) begin
            if (!rst_n) first <= 2'd0;
            else if (|winner) begin
                first <= winner[0] ? 2'd1 : winner[1] ? 2'd2 : 2'd0;
                if (write_en) mem[row] <= payload;
                else response <= mem[row];
            end
        end
    end
endmodule
