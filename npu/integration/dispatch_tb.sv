`timescale 1ns/1ps
// Flush both an unfinished exponential and a blocked response. Change
// source buses immediately after the handshake to check the snapshot.
module dispatch_tb;
    reg clk=0, rst_n=0, in_valid=0, out_ready=0;
    reg [63:0] in_word;
    reg [8191:0] in_a, expected;
    wire in_ready, out_valid, out_illegal;
    wire [3:0] out_dst;
    wire [8191:0] out_data;
    npu_exp_dispatch dut(.clk,.rst_n,.in_valid,.in_ready,.in_word,.in_a,.in_b(8192'd0),
        .in_bf16(1'b0),.out_ready,.out_valid,.out_dst,.out_illegal,.out_data);

    task tick;
        begin #1 clk=1; #1 clk=0; end
    endtask
    task flush;
        begin
            rst_n=0;
            tick;
            rst_n=1;
            #1;
            if ({in_ready,out_valid}!==2'b10) $fatal(1,"stale dispatch state");
        end
    endtask
    task send(input [63:0] word);
        begin
            in_word=word;
            in_valid=1;
            #1;
            if (in_ready!==1) $fatal(1,"dispatch unavailable");
            tick;
            in_valid=0;
            in_word='x;
            in_a='x;
        end
    endtask
    task busy(input integer cycles);
        repeat (cycles) begin
            if ({in_ready,out_valid}!==2'b00) $fatal(1,"early completion");
            tick;
        end
    endtask
    initial begin
        flush;
        in_a=0;
        send(64'h35030000_00000000);
        busy(415);
        flush;
        for (integer i=0;i<256;i=i+1) begin
            in_a[32*i+:32]=i%7==0 ? 32'hbe9fe000 : 32'd0;
            expected[32*i+:32]=i%7==0 ? 32'h3f3b56de : 32'h3f800000;
        end
        send(64'h35090000_00000000);
        busy(416);
        repeat (4) begin
            if ({in_ready,out_valid,out_illegal,out_dst,out_data}!=={3'b010,4'd9,expected})
                $fatal(1,"VEXP response under backpressure");
            tick;
        end
        flush;
        send(64'h3b040000_3f000000);
        busy(16);
        if ({out_valid,out_illegal,out_dst,out_data}!=={2'b10,4'd4,{256{32'h3f000000}}})
            $fatal(1,"ordinary result after reset");
        // Accept an illegal VEXP while consuming the ordinary result.
        out_ready=1;
        send(64'h35050000_00000001);
        out_ready=0;
        #1;
        if ({in_ready,out_valid,out_illegal,out_dst,out_data}!=={3'b011,4'd5,8192'd0})
            $fatal(1,"illegal VEXP");
        out_ready=1;
        tick;
        if ({in_ready,out_valid}!==2'b10) $fatal(1,"drain");
        $display("PASS dispatch cycles=416 stalls=4");
    end
endmodule
