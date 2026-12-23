`timescale 1ns/1ps
// In-order core. imem must hold the word for this PC until issue or cancellation.
// A non-DMA sink snapshots all its sources on valid && ready. It presents its
// pending destination masks from the following cycle until data is consumable.
// Local writes are blocking: sink_ready must prevent early local consumers.
module npu_core_ctrl #(
    parameter [19:0] LAST_SEQ = 20'hfffff,
    // Only a parent with a rendezvous and a publication barrier may issue D8.
    parameter bit COLLECTIVE = 0
) (
    input wire clk, rst_n, enable, cancel,
    input wire [16:0] words, shared_blocks,
    input wire imem_valid,
    input wire [63:0] imem_word,
    input wire [3:0] dma_done,
    input wire [15:0] v_pending,
    input wire [7:0] acc_pending,
    input wire sink_ready,
    output reg [15:0] pc,
    output reg [19:0] seq,
    output reg halted,
    output reg [3:0] busy, complete,
    output wire [63:0] decoded,
    output wire issue_valid, wait_stall, operand_stall,
    output wire [3:0] cause
);
    localparam [7:0] IN=1, OUT=2, WAIT_T=3, LOOP_T=64, EXIT_T=255;
    wire [7:0] op, d, a, b;
    wire [15:0] l, s;
    wire bad_format, local_read, local_write;
    wire [15:0] vr, vw;
    wire [7:0] ar, aw;
    npu_decode decode(.word(imem_word), .op, .d, .a, .b, .l, .s,
        .illegal(bad_format), .vr, .vw, .ar, .aw, .local_read, .local_write);
    assign decoded = {op,d,a,b,l,s};
    reg [15:0] v_valid;
    reg [7:0] acc_valid;
    reg [16383:0] local_valid;
    reg [3:0] writes_shared;
    reg [13:0] local_slot [0:3];
    reg [15:0] shared_slot [0:3];
    reg [15:0] start_pc, end_pc, remaining;
    wire in_loop = remaining != 0;
    wire [1:0] token = d[1:0];
    wire [13:0] local_id = l[13:0];
    wire dma = op == IN || op == OUT;
    wire take_wait = op == WAIT_T;
    wire [16:0] next_pc = {1'b0,pc} + 17'd1;
    wire [16:0] body_end = {1'b0,pc} + {1'b0,s};
    wire run = rst_n && enable;
    wire active = run && !halted;
    wire sample = active && imem_valid;
    // A token remains exclusively owned through WAIT, even after done.
    reg alias_error;
    always @* begin
        alias_error = 0;
        for (integer i=0; i<4; i=i+1) if (busy[i]) begin
            if ((dma || local_read || local_write) && local_slot[i] == local_id)
                alias_error = 1;
            if (dma && (writes_shared[i] || op == OUT) && shared_slot[i] == s)
                alias_error = 1;
        end
    end
    wire descriptor_error = words == 0 || words > 65536 || shared_blocks == 0 ||
                            shared_blocks > 65536 || {1'b0,pc} >= words;
    // Last PC must be EXIT. Reserve at least that last word after each LOOP body.
    wire flow_error = ((op == EXIT_T) != (next_pc == words)) ||
        (op == LOOP_T && (in_loop || body_end + 17'd1 >= words)) ||
        (op == EXIT_T && in_loop);
    wire bad_token = (dma && busy[token]) || (take_wait && !busy[token]) ||
                     (op == EXIT_T && busy != 0);
    wire read_error = (local_read && !local_valid[local_id]) ||
                      |(vr & ~v_valid) || |(ar & ~acc_valid);
    // Faults never depend on cancel or issue acceptance, avoiding a loop through the global OR.
    assign cause = !run ? 0 :
                   |(dma_done & (~busy | complete)) ? 1 :
                   active && descriptor_error ? 2 :
                   !sample ? 0 :
                   bad_format || (op == 8'hd8 && !COLLECTIVE) ? 3 :
                   flow_error ? 4 :
                   seq == LAST_SEQ && op != EXIT_T ? 5 :
                   dma && {1'b0,s} >= shared_blocks ? 6 :
                   bad_token ? 7 :
                   alias_error ? 8 :
                   read_error ? 9 : 0;
    assign wait_stall = sample && cause == 0 && take_wait && !complete[token];
    assign operand_stall = sample && cause == 0 &&
        (|((vr | vw) & v_pending) || |((ar | aw) & acc_pending) ||
         (op == EXIT_T && (|v_pending || |acc_pending)));
    assign issue_valid = sample && !cancel && cause == 0 && !wait_stall && !operand_stall;
    wire fire = issue_valid && sink_ready;
    always @(posedge clk) begin
        if (!run) begin
            pc <= 0;
            seq <= 0;
            halted <= 0;
            v_valid <= 0;
            acc_valid <= 0;
            local_valid <= 0;
            busy <= 0;
            complete <= 0;
            writes_shared <= 0;
            remaining <= 0;
            start_pc <= 0;
            end_pc <= 0;
        end else if (!cancel && cause == 0) begin
            complete <= complete | dma_done;
            if (fire) begin
                if (op == EXIT_T) halted <= 1;
                else begin
                    seq <= seq + 1'b1;
                    pc <= next_pc[15:0];
                end
                if (op == LOOP_T) begin
                    start_pc <= next_pc[15:0];
                    end_pc <= body_end[15:0];
                    remaining <= l;
                end else if (in_loop && pc == end_pc) begin
                    remaining <= remaining - 1'b1;
                    if (remaining != 1) pc <= start_pc;
                end
                if (dma) begin
                    busy[token] <= 1;
                    local_slot[token] <= local_id;
                    shared_slot[token] <= s;
                    writes_shared[token] <= op == OUT;
                end else if (take_wait) begin
                    busy[token] <= 0;
                    complete <= (complete | dma_done) & ~(4'b1 << token);
                    if (!writes_shared[token]) local_valid[local_slot[token]] <= 1;
                end else if (local_write) local_valid[local_id] <= 1;
                v_valid <= v_valid | vw;
                acc_valid <= acc_valid | aw;
            end
        end
    end
endmodule
