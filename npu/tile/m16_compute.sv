`timescale 1ns/1ps
// One blocking NPU compute core. External NI consumes accepted DMA commands.
// The memory port addresses one 32 B row of a 16 x 16 16-bit tile per handshake.
module m16_compute (
    input wire clk,rst_n,enable,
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
    input wire bf16
);
    import mesh16_fp::*;
    localparam [2:0] IDLE=0, LOAD=1, STORE=2, MATRIX=3, WRITEBACK=4;
    reg [2:0] state;
    reg failed,mode,clear_acc;
    reg [3:0] dst,beat;
    reg [13:0] block_addr;
    reg [8191:0] vlm[0:15],acc[0:7];
    reg [8191:0] lhs,rhs,saved_acc;
    reg [7679:0] load_rows;

    wire [3:0] cause,unused_busy,unused_complete;
    wire valid,unused_wait,unused_operand;
    wire [7:0] op=decoded[63:56];
    wire [3:0] vd=decoded[51:48],va=decoded[43:40],vb=decoded[35:32];
    wire supported=op==1 || op==2 || op==3 || op==16 || op==17 ||
                   op==32 || op==33 || op==64 || op==255;
    wire run=rst_n && enable;
    wire fetch=state==IDLE && !failed;
    wire result_valid,result_bf16;
    wire bad_result=state==WRITEBACK && result_valid && result_bf16!=mode;
    assign fault=run && (failed || |cause || (fetch && !halted && !supported) || bad_result);

    // No new instruction is sampled until the preceding local access or
    // matrix writeback finishes. DMA completions remain live during stalls.
    m16_core_ctrl ctrl(
        .clk,.rst_n,.enable,.cancel(fault),.words,.shared_blocks,
        .imem_valid(fetch),.imem_word,.dma_done,.v_pending(16'd0),.acc_pending(8'd0),
        .sink_ready(fetch),.pc,.seq,.halted,.busy(unused_busy),.complete(unused_complete),
        .decoded,.issue_valid(valid),.wait_stall(unused_wait),
        .operand_stall(unused_operand),.cause
    );
    assign issue=valid && fetch;

    // Do not build a combinational path from NI completion to port request.
    assign mem_valid=run && !failed && (state==LOAD || state==STORE);
    assign mem_store=state==STORE;
    assign mem_addr={block_addr,beat};
    wire [511:0] store_row=saved_acc[{beat,9'b0}+:512];
    wire [511:0] load_row,left_column;
    wire [511:0] right_row=rhs[{beat,9'b0}+:512];
    for (genvar g=0;g<16;g=g+1) begin : lanes
        assign load_row[32*g+:32]=widen(mode,mem_rdata[16*g+:16]);
        assign mem_wdata[16*g+:16]=narrow(mode,store_row[32*g+:32]);
        assign left_column[32*g+:32]=lhs[512*g+32*int'(beat)+:32];
    end

    wire matrix_ready;
    wire [8191:0] result;
    wire [4095:0] unused_store;
    wire matrix_valid=run && !failed && state==MATRIX;
    wire result_ready=run && !failed && state==WRITEBACK;
    mesh16_fp_tile #(.K_PAR(1)) matrix(
        .clk,.rst_n(run && !failed),
        .in_valid(matrix_valid),.in_ready(matrix_ready),
        .in_bf16(mode),.in_zero(clear_acc),
        .in_a(left_column),.in_b(right_row),.in_acc(saved_acc),
        .out_valid(result_valid),.out_ready(result_ready),.out_bf16(result_bf16),
        .out_acc(result),.out_store(unused_store)
    );

    always @(posedge clk) begin
        if (!run) begin
            state<=IDLE;
            failed<=0;
            beat<=0;
            block_addr<=0;
            dst<=0;
            mode<=0;
            clear_acc<=0;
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
                    17: begin saved_acc<=acc[vd[2:0]]; state<=STORE; end
                    32,33: begin
                        lhs<=vlm[va];
                        rhs<=vlm[vb];
                        clear_acc<=op==32;
                        saved_acc<=op==32 ? 8192'd0 : acc[vd[2:0]];
                        state<=MATRIX;
                    end
                    default: state<=IDLE; // external DMA or controller-local command
                endcase
            end
            LOAD: if (mem_valid && mem_ready) begin
                if (beat==15) begin
                    vlm[dst]<={load_row,load_rows};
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
            MATRIX: if (matrix_valid && matrix_ready) begin
                if (beat==15) state<=WRITEBACK;
                else beat<=beat+1'b1;
            end
            WRITEBACK: if (result_valid && result_ready) begin
                acc[dst[2:0]]<=result;
                state<=IDLE;
            end
            default: failed<=1;
        endcase
    end
endmodule
