`timescale 1ns/1ps
module vector_tb;
    import mesh16_fp::*;
    logic clk,rst_n,in_valid,in_bf16,out_ready;
    logic [63:0] in_word;
    logic [8191:0] in_a,in_b;
    wire in_ready,out_valid,out_illegal;
    wire [3:0] out_dst;
    wire [8191:0] out_data;
    mesh16_vector dut(.*);
    logic [8191:0] expected;
    logic [4095:0] stored;
    logic [3:0] dst;
    logic rejected, bf, model_store;
    integer fd,trace_fd,requests,stalls,s,cycles,n,i,k,latency;
    task automatic tick;
        begin
            #2 clk=1;
            #3 clk=0;
            cycles=cycles+1;
        end
    endtask
    task automatic check_result;
        begin
            if (out_valid!==1'b1 || out_illegal!==rejected || out_dst!==dst)
                $fatal(1,"metadata vector %0d at %0d",requests,cycles);
            if (out_data!==expected)
                for (i=0;i<256;i=i+1)
                    if (out_data[32*i+:32]!==expected[32*i+:32])
                        $fatal(1,"result mismatch case=%0d lane=%0d want=%h got=%h",
                               requests,i,expected[32*i+:32],out_data[32*i+:32]);
            if (model_store)
                for (i=0;i<256;i=i+1)
                    if (narrow(bf,out_data[32*i+:32])!==stored[16*i+:16])
                        $fatal(1,"CModel VST mismatch case=%0d lane=%0d want=%h got=%h",
                               requests,i,stored[16*i+:16],narrow(bf,out_data[32*i+:32]));
        end
    endtask
    initial begin
        fd=$fopen("vector.txt","r");
        trace_fd=$fopen("trace.csv","w");
        if (!fd || !trace_fd) $fatal(1,"vector trace files");
        $fdisplay(trace_fd,"id,issue_cycle,word,bf16,exec_cycles,stall_cycles,illegal,cmodel");
        cycles=0;
        requests=0;
        clk=0;
        in_valid=0;
        rst_n=0;
        out_ready=0;
        in_word=0;
        in_bf16=0;
        in_a=0;
        in_b=0;
        tick();
        // Flush both an unfinished tile and a pending error.
        rst_n=1;
        in_valid=1;
        in_word=64'h3000000000000000;
        tick();
        in_valid=0;
        repeat (4) tick();
        if (in_ready!==0 || out_valid!==0) $fatal(1,"busy");
        rst_n=0;
        tick();
        rst_n=1;
        in_valid=1;
        in_word=0;
        tick();
        if (out_valid!==1 || out_illegal!==1 || in_ready!==0) $fatal(1,"bad opcode");
        rst_n=0;
        in_valid=0;
        tick();
        rst_n=1;
        #1;
        if (out_valid!==0 || in_ready!==1) $fatal(1,"reset flush");
        while (!$feof(fd)) begin
            n=$fscanf(fd,"%h %b %h %h %h %b %d %d %b %h\n",in_word,in_bf16,in_a,in_b,
                      expected,rejected,latency,stalls,model_store,stored);
            if (n!=10) $fatal(1,"input case=%0d fields=%0d",requests,n);
            dst=in_word[51:48];
            bf=in_bf16;
            in_valid=1;
            out_ready=1;
            #1;
            if (in_ready!==1 || out_valid!==(requests!=0))
                $fatal(1,"simultaneous issue and writeback case=%0d",requests);
            $fdisplay(trace_fd,"%0d,%0d,%h,%b,%0d,%0d,%b,%b",requests,cycles,in_word,
                      bf,latency,stalls,rejected,model_store);
            tick();
            // A source may alias the destination. Change all input buses once accepted.
            in_valid=0;
            in_a='x;
            in_b='x;
            in_word='x;
            in_bf16=~bf;
            out_ready=0;
            for (k=0;k<latency;k=k+1) begin
                #1;
                if (out_valid!==0 || in_ready!==0) $fatal(1,"latency vector=%0d k=%0d",requests,k);
                tick();
            end
            for (s=0;s<stalls;s=s+1) begin
                #1;
                if (in_ready!==0) $fatal(1,"backpressure");
                check_result();
                tick();
            end
            #1;
            check_result();
            requests=requests+1;
        end
        in_valid=0;
        out_ready=1;
        tick();
        if (out_valid!==0 || in_ready!==1) $fatal(1,"drain");
        $fclose(trace_fd);
        $display("PASS vectors=%0d cycles=%0d",requests,cycles);
        $finish;
    end
endmodule
