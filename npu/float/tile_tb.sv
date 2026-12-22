`timescale 1ns/1ps
module tile_tb #(parameter integer FEEDBACK=0);
    logic clk, rst_n, in_valid, in_bf16, in_zero, out_ready;
    logic [8191:0] in_a, in_b;
    wire [2:0] in_dst=3'd0;
    wire [2:0] out_dst;
    wire [7:0] pending;
    logic [8191:0] seed, exp_acc;
    logic [4095:0] exp_store;
    logic exp_ready, exp_valid, exp_bf16;
    wire in_ready, out_valid, out_bf16;
    wire [8191:0] out_acc;
    wire [4095:0] out_store;
    // 128³ continuous stream: the previous output feeds the next K16 tile.
    // No software-supplied accumulator value enters the DUT in that mode.
    wire [8191:0] in_acc = FEEDBACK ? out_acc : seed;
    npu_fp_tile dut(.advance(1'b1),.packed16(1'b0),.*);
    integer fd, trace_fd, i, j, n, outputs;
    initial begin
        fd = $fopen("tile.txt","r");
        trace_fd = $fopen("trace.csv","w");
        if (!fd || !trace_fd) $fatal(1,"tile trace files");
        $fdisplay(trace_fd,"cycle,reset_n,in_valid,in_ready,out_valid,out_ready,bf16,acc00,store00");
        i=0;
        outputs=0;
        clk=0;
        while (!$feof(fd)) begin
            n=$fscanf(fd,"%b %b %b %b %b %h %h %h %b %b %b %h %h\n",
                      rst_n,in_valid,in_bf16,in_zero,out_ready,in_a,in_b,seed,
                      exp_ready,exp_valid,exp_bf16,exp_acc,exp_store);
            if (n!=13) $fatal(1,"tile stimulus at cycle=%0d fields=%0d",i,n);
            #4;
            $fdisplay(trace_fd,"%0d,%b,%b,%b,%b,%b,%b,%h,%h",i,rst_n,in_valid,in_ready,
                      out_valid,out_ready,out_bf16,out_acc[31:0],out_store[15:0]);
            if ({in_ready,out_valid} !== {exp_ready,exp_valid})
                $fatal(1,"flow control cycle=%0d want %b%b got %b%b",i,exp_ready,exp_valid,in_ready,out_valid);
            if (out_valid) begin
                if (out_bf16!==exp_bf16) $fatal(1,"bad dtype at cycle=%0d",i);
                if (out_acc!==exp_acc || out_store!==exp_store)
                    for (j=0;j<256;j=j+1)
                        if ({out_acc[32*j+:32],out_store[16*j+:16]}!==
                            {exp_acc[32*j+:32],exp_store[16*j+:16]})
                            $fatal(1,"result mismatch cycle=%0d lane=%0d want=%h/%h got=%h/%h",
                                   i,j,exp_acc[32*j+:32],exp_store[16*j+:16],
                                   out_acc[32*j+:32],out_store[16*j+:16]);
                if (out_ready) outputs=outputs+1;
            end
            #1 clk=1;
            #5 clk=0;
            i=i+1;
        end
        $fclose(trace_fd);
        $display("PASS K16 edges=%0d outputs=%0d",i,outputs);
        $finish;
    end
endmodule
