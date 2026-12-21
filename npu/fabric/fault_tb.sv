`timescale 1ns/1ps
module fault_tb;
    bit clk,rst_n,submit,rx_valid,ack_valid,push,req;
    reg [1056:0] ret,write_p;
    reg [29:0] ack,read_p;
    wire [3:0] done;
    wire local_we,ni_error,slice_error,we,ack_tx,resp,ni_idle,slice_idle;
    npu_ni #(.NODE(7)) ni(
        .clk,.rst_n,.submit,.store(1'b0),.token(2'b0),.local_addr(14'b0),.shared_addr(16'b0),
        .dma_done(done),.rd_ready(1'b1),.tx_ready(1'b1),.rx_valid,.rx_packet(ret),
        .ack_valid,.ack_packet(ack),.local_in(1024'b0),.local_we,.protocol_fault(ni_error),.idle(ni_idle));
    npu_slice #(.NODE(6)) slice(
        .clk,.rst_n,.rd_valid(req),.rd_packet(read_p),.tx_valid(resp),.tx_ready(1'b1),
        .rx_valid(push),.rx_packet(write_p),.ack_valid(ack_tx),.ack_ready(1'b1),
        .read_data(1024'b0),.we,.protocol_fault(slice_error),.idle(slice_idle));
    always #5 clk=~clk;
    task automatic clear;
        begin
            submit=0;rx_valid=0;ack_valid=0;push=0;req=0;
            rst_n=0;
            repeat (2) @(negedge clk);
            rst_n=1; #1;
            if ({ni_error,slice_error,ni_idle,slice_idle}!==4'b0011) $fatal(1,"reset");
        end
    endtask
    task automatic bad_return;
        begin
            #1;
            if (local_we!==0 || done!==0) $fatal(1,"bad return changed state");
            @(negedge clk);
            if (ni_error!==1) $fatal(1,"missing NI fault");
        end
    endtask
    task automatic bad_slice;
        begin
            #1;
            if (we!==0) $fatal(1,"bad beat wrote memory");
            @(negedge clk);
            if ({slice_error,ack_tx,resp}!==3'b100) $fatal(1,"slice failed to contain malformed beat");
        end
    endtask
    initial begin
        clear();
        ack_valid=1; ack={16'd0,2'd0,6'd6,6'd7};
        bad_return();
        clear();
        submit=1; @(negedge clk); submit=0; @(negedge clk);
        rx_valid=1; ret={1024'd1,1'b0,2'd3,16'd0,2'd0,6'd6,6'd7};
        bad_return();
        clear();
        push=1; write_p={1024'd7,1'b1,2'd3,16'd0,2'd0,6'd7,6'd6};
        bad_slice();
        clear();
        push=1; write_p={1024'd7,1'b1,2'd0,16'd0,2'd0,6'd7,6'd6};
        #1; if (we!==1) $fatal(1,"missing first write");
        @(negedge clk);
        if (slice_idle!==0) $fatal(1,"lost incomplete write");
        bad_slice();
        clear();
        req=1; read_p={16'd1,2'd0,6'd7,6'd6};
        bad_slice();
        clear();
        $display("FAULT_PASS cases=5");
        $finish;
    end
endmodule
