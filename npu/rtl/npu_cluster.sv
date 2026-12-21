`timescale 1ns/1ps
// One launch at a time. Reset, cancellation and final drain are architectural
// boundaries; quiescent must imply no completion can arrive from the old launch.
module npu_cluster #(
    parameter [19:0] LAST_SEQ=20'hfffff
) (
    input wire clk, rst_n, launch_valid, external_quiescent, completion_ready,
    input wire [15:0] launch_mask,
    input wire [15:0][16:0] program_words,
    input wire [16:0] shared_blocks,
    input wire [15:0] imem_valid, sink_ready,
    input wire [15:0][63:0] imem_word,
    input wire [15:0][3:0] dma_done,
    input wire [15:0][15:0] v_pending,
    input wire [15:0][7:0] acc_pending,
    output wire launch_ready, draining, aborting, completion_valid,
    output reg failed,
    output reg [15:0] active, fault_mask,
    output reg [15:0][3:0] fault_cause,
    output wire [15:0] issue_valid, halted, wait_stall, operand_stall,
    output wire [15:0][15:0] pc,
    output wire [15:0][19:0] seq,
    output wire [15:0][63:0] decoded,
    output wire [15:0][3:0] busy, complete
);
    localparam [1:0] IDLE=0, RUN=1, DRAIN=2, REPORT=3;
    reg [1:0] state;
    reg [15:0][16:0] size;
    reg [16:0] shared_limit;
    wire [15:0][3:0] cause;
    wire [15:0] faults;
    wire running = rst_n && state == RUN;
    assign launch_ready = rst_n && state == IDLE && external_quiescent;
    assign draining = rst_n && state == DRAIN;
    assign aborting = (running && |faults) || (draining && failed);
    assign completion_valid = rst_n && state == REPORT;
    for (genvar i=0; i<16; i=i+1) begin : core
        assign faults[i] = |cause[i];
        npu_core_ctrl #(.LAST_SEQ(LAST_SEQ)) ctrl (
            .clk, .rst_n, .enable(running && active[i]), .cancel(aborting),
            .words(size[i]), .shared_blocks(shared_limit),
            .imem_valid(imem_valid[i]), .imem_word(imem_word[i]),
            .dma_done(dma_done[i]), .sink_ready(sink_ready[i]),
            .v_pending(v_pending[i]), .acc_pending(acc_pending[i]),
            .pc(pc[i]), .seq(seq[i]), .halted(halted[i]),
            .busy(busy[i]), .complete(complete[i]), .decoded(decoded[i]),
            .issue_valid(issue_valid[i]), .wait_stall(wait_stall[i]),
            .operand_stall(operand_stall[i]), .cause(cause[i])
        );
    end
    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            active <= 0;
            failed <= 0;
            fault_mask <= 0;
            fault_cause <= 0;
        end else case (state)
            IDLE: if (launch_valid && launch_ready) begin
                size <= program_words;
                shared_limit <= shared_blocks;
                active <= launch_mask;
                failed <= launch_mask == 0;
                state <= launch_mask == 0 ? DRAIN : RUN;
            end
            RUN: begin
                if (|faults) begin
                    fault_mask <= faults;
                    fault_cause <= cause;
                    failed <= 1;
                    state <= DRAIN;
                end else if ((active & halted) == active) state <= DRAIN;
            end
            DRAIN: if (external_quiescent) state <= REPORT;
            REPORT: if (completion_ready) begin
                state <= IDLE;
                active <= 0;
                fault_mask <= 0;
                fault_cause <= 0;
                failed <= 0;
            end
        endcase
    end
endmodule
