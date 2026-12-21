`timescale 1ns/1ps
// Preserve the baseline client's held-request interface. Internally pipeline exactly
// one aligned LDS block (client 0) or one 128 B pack group (client 2).
// No read may be issued past that group, even when the consumer is waiting.
module npu_read_bridge #(
    parameter integer BLOCKS=64,
    parameter bit PIPE_LSU=1,
    parameter bit PIPE_DMA=1
) (
    input wire clk, rst_n,
    input wire [2:0] valid, store,
    input wire [2:0][17:0] addr,
    input wire [2:0][255:0] wdata,
    output wire [2:0] ready,
    output wire [2:0][255:0] rdata,
    output wire conflict, fault
);
    wire [2:0] req, take, result, consume, bad;
    wire [2:0][17:0] request_addr, result_addr;
    wire overflow;
    npu_local_pipe #(.BLOCKS(BLOCKS)) banks(
        .clk,.rst_n,.valid(req),.store,.addr(request_addr),.wdata,.ready(take),
        .rsp_valid(result),.rsp_ready(consume),.rsp_addr(result_addr),.rdata,
        .conflict,.fault(overflow));
    assign fault = overflow || (|bad);
    for (genvar p=0; p<3; p=p+1) begin : client
        localparam [4:0] LEN = p==0 && PIPE_LSU ? 5'd16 : p==2 && PIPE_DMA ? 5'd4 : 5'd1;
        localparam [17:0] MASK = 18'(LEN)-18'd1;
        reg [17:0] base;
        reg [4:0] issued, retired;
        wire active = issued!=0;
        wire reading = valid[p] && !store[p];
        wire [17:0] expected = base+18'(retired);
        // A fault stops the launch. Stable enable and a contiguous sequence of
        // held valid requests are mandatory while any group is active.
        wire order_error = active && (!reading || addr[p]!=expected);
        wire align_error = !active && reading && |(addr[p] & MASK);
        wire response_error = result[p] && (!active || result_addr[p]!=expected || retired>=issued);
        wire direction_error = (p==1 && reading) || (p==2 && valid[p] && store[p]);
        assign bad[p] = rst_n && (order_error || align_error || response_error || direction_error);
        assign request_addr[p] = active ? base+18'(issued) : addr[p];
        assign req[p] = valid[p] && !bad[p] && issued<LEN;
        assign consume[p] = reading && !bad[p];
        // A write is complete on the actual bank grant. A read completes only
        // on data return, never merely on accepting its address.
        assign ready[p] = store[p] ? take[p] : (consume[p] && result[p]);
        always @(posedge clk) begin
            if (!rst_n) begin
                issued<=0;
                retired<=0;
                base<=0;
            end else if (consume[p] && result[p] && retired==LEN-1'b1) begin
                issued<=0;
                retired<=0;
            end else begin
                if (take[p] && reading) begin
                    issued<=issued+1'b1;
                    if (!active) base<=addr[p];
                end
                if (consume[p] && result[p]) retired<=retired+1'b1;
            end
        end
    end
endmodule
