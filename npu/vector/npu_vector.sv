`timescale 1ns/1ps
// Single-issue vector tile. Each of 16 lanes owns one row of the output.
// Input instruction is a NPU.v0.2 word and both sources are pre-read VLMs.
module npu_vector (
    input wire clk, rst_n, in_valid, in_bf16,
    output wire in_ready,
    input wire [63:0] in_word,
    input wire [8191:0] in_a, in_b,
    output wire out_valid, out_illegal,
    input wire out_ready,
    output wire [3:0] out_dst,
    output wire [8191:0] out_data
);
    import npu_fp::*;
    import npu_vec_fp::*;
    localparam logic [7:0] ADD=48,SUB=49,MUL=50,MAX=51,MIN=52,
        RCP=54,RSQRT=55,TRANS=56,RSUM=57,RMAX=58,FIL=59,ROUND=60,ROW=61,COL=62,ZERO_TAIL=63;

    function automatic logic legal(input logic [63:0] word);
        logic [7:0] op, dst, a, b;
        logic [31:0] bits;
        begin
            {op,dst,a,b,bits}=word;
            case (op)
                ADD,SUB,MUL,MAX,MIN: legal=dst<16 && a<16 && b<16 && bits==0;
                RCP,RSQRT,ROW,COL,TRANS,ROUND: legal=dst<16 && a<16 && b==0 && bits==0;
                RSUM,RMAX,ZERO_TAIL: legal=dst<16 && a<16 && b>=1 && b<=16 && bits==0;
                FIL: legal=dst<16 && a==0 && b==0;
                default: legal=0;
            endcase
        end
    endfunction

    logic [8191:0] src_a, src_b;
    logic bf, busy, pending, illegal;
    logic [7:0] opcode;
    logic [3:0] column, dst;
    logic [4:0] cols;
    // All lanes finish a column together. VRCP skips the 26 sqrt steps.
    logic [5:0] phase;
    wire [5:0] first_phase=opcode==RCP ? 6'd26 : 6'd0;
    // Independent columns stream through the six-stage ALU. A reduction
    // instead waits for the rounded feedback before reading the next column.
    wire stream=opcode==ADD || opcode==SUB || opcode==MUL;
    wire column_done=(opcode==RCP || opcode==RSQRT) ? phase==58 :
                     (stream || opcode==RSUM) ? phase==6 :
                     opcode==ROUND ? phase==2 : 1'b1;
    wire [3:0] read_column=stream ? column+phase[3:0] : column;
    logic [31:0] bits;

    wire reduction = opcode==RSUM || opcode==RMAX;
    wire last = reduction ? {1'b0,column}+5'd1==cols : column==15;
    assign in_ready = rst_n && !busy && (!pending || out_ready);
    wire accept = in_valid && in_ready;
    assign out_valid = rst_n && pending;
    assign out_dst = dst;
    assign out_illegal = illegal;

    always @(posedge clk) begin
        if (!rst_n) begin
            busy<=0;
            pending<=0;
            illegal<=0;
            column<=0;
            dst<=0;
            phase<=0;
        end else if (accept) begin
            busy<=legal(in_word);
            pending<=!legal(in_word);
            illegal<=!legal(in_word);
            {opcode,dst,cols,bits}<={in_word[63:56],in_word[51:48],in_word[36:32],in_word[31:0]};
            bf<=in_bf16;
            src_a<=in_a;
            src_b<=in_b;
            column<=0;
            phase<=in_word[63:56]==RCP ? 6'd26 : 6'd0;
        end else if (busy && !column_done) begin
            phase<=phase+1'b1;
        end else if (busy) begin
            if (!stream) phase<=first_phase;
            column<=column+1'b1;
            if (last) begin
                busy<=0;
                pending<=1;
            end
        end else if (out_ready) pending<=0;
    end

    wire [31:0] a_row0 = src_a[column*32+:32];
    generate
        for (genvar row=0;row<16;row=row+1) begin : lanes
            logic [511:0] result;
            logic [31:0] acc;
            wire [511:0] a_line=src_a[512*row+:512], b_line=src_b[512*row+:512];
            wire [31:0] x=a_line[32*read_column+:32], y=b_line[32*read_column+:32];
            wire [31:0] prev=(column!=0) ? acc : (opcode==RSUM ? 32'd0 : 32'hff80_0000);
            wire [31:0] lhs=reduction ? prev : x;
            wire [31:0] rhs=reduction ? x : {y[31]^(opcode==SUB),y[30:0]};
            wire [31:0] arithmetic;
            npu_vec_alu alu(.clk,.multiply(opcode==MUL),.x(lhs),.y(rhs),.result(arithmetic));
            wire [31:0] bound=extreme(lhs,rhs,opcode!=MIN);
            wire [31:0] inv;
            npu_vec_sfu sfu(.clk,.rsqrt(opcode==RSQRT),.phase,.x,.result(inv));
            reg [15:0] packed_value;
            reg [31:0] rounded;
            always @(posedge clk) begin
                packed_value<=narrow(bf,x);
                rounded<=widen(bf,packed_value);
            end
            logic [31:0] selected;
            always @* begin
                case (opcode)
                    ADD,SUB,RSUM,MUL: selected=arithmetic;
                    MAX,MIN,RMAX: selected=bound;
                    RCP,RSQRT: selected=inv;
                    TRANS: selected=src_a[(column*16+row)*32+:32];
                    FIL: selected=bits;
                    ROUND: selected=rounded;
                    ROW: selected=a_row0;
                    COL: selected=a_line[31:0];
                    ZERO_TAIL: selected={1'b0,column}<cols ? x : 32'd0;
                    default: selected=0;
                endcase
            end
            always @(posedge clk) begin
                if (rst_n && busy && column_done) begin
                    if (reduction) begin
                        acc<=selected;
                        if (last) result<={16{selected}};
                    end else result[32*column+:32]<=selected;
                end
            end
            assign out_data[512*row+:512]=illegal ? 512'd0 : result;
        end
    endgenerate
endmodule
