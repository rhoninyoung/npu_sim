// Check the timing projection independently of the production tensor regression.
module core_chain_tb;
    import npu_fp::*;
    reg clk=0, rst_n=0, advance=1, out_ready=1, in_valid=0, in_bf16, packed16, in_zero;
    reg [2:0] in_dst;
    reg [511:0] a,b;
    reg [255:0] packed_a,packed_b;
    reg [31:0] in_acc, expected;
    wire in_ready,out_valid,out_bf16;
    wire [2:0] out_dst;
    wire [7:0] pending;
    wire [31:0] out_acc;
    wire [15:0] out_store;
    chain dut(.*);

    reg [120:0] valid=0;
    reg [35:0] reference[0:120];
    reg [7:0] mask;
    integer sent=0, received=0, stalls=0;
    // Two writes to ACC5 reach the tail in consecutive advancing cycles.
    // Only the last writer can make the slot readable via forwarding.
    task check_tail(input step,ready,busy);
        begin
            advance=step;
            out_ready=ready;
            #1;
            if (out_dst!==5 || out_valid!==step || in_ready!==(step && ready) ||
                pending!==(busy ? 8'h20 : 8'h00))
                $fatal(1,"ACC5 tail step=%b ready=%b pending=%h",step,ready,pending);
            #1 clk=1;
            #1 clk=0;
        end
    endtask
    initial begin
        #1 clk=1;
        #1 clk=0;
        rst_n=1;
        for(integer cycle=0;cycle<600;cycle=cycle+1) begin
            advance=cycle<160 || cycle%11!=0;
            out_ready=cycle<160 || cycle%13!=0;
            in_valid=cycle<160 || (cycle<395 && cycle%7!=0);
            in_bf16=cycle[0];
            packed16=cycle[1];
            in_zero=cycle[2];
            in_dst=cycle[5:3];
            in_acc=$urandom;
            expected=in_zero ? 32'd0 : in_acc;
            for(integer k=0;k<16;k=k+1) begin
                a[32*k+:32]=32'h3f000000 | ($urandom & 32'h80ffffff);
                b[32*k+:32]=32'h3f000000 | ($urandom & 32'h80ffffff);
                packed_a[16*k+:16]=16'($urandom);
                packed_b[16*k+:16]=16'($urandom);
                expected=fma16(in_bf16,
                    packed16 ? packed_a[16*k+:16] : narrow(in_bf16,a[32*k+:32]),
                    packed16 ? packed_b[16*k+:16] : narrow(in_bf16,b[32*k+:32]), expected);
            end
            #1;
            mask=0;
            for(integer i=0;i<121;i=i+1)
                if(valid[i] && (i!=120 || !advance || !out_ready)) mask[reference[i][34:32]]=1;
            if(pending!==mask || in_ready!==(advance && (!valid[120] || out_ready)) ||
               out_valid!==(advance && valid[120])) $fatal(1,"control mismatch at %d",cycle);
            if(out_valid && out_ready) begin
                if({out_bf16,out_dst,out_acc}!==reference[120] ||
                   out_store!==narrow(out_bf16,out_acc)) $fatal(1,"data mismatch at %d",cycle);
                received=received+1;
            end
            if(in_ready) begin
                for(integer j=120;j>0;j=j-1) reference[j]=reference[j-1];
                reference[0]={in_bf16,in_dst,expected};
                valid={valid[119:0],in_valid};
                if(in_valid) sent=sent+1;
            end else stalls=stalls+1;
            #1 clk=1;
            #1 clk=0;
        end
        if(sent<300 || sent!=received || stalls==0 || valid!=0) $fatal(1,"incomplete test");
        advance=1;
        out_ready=1;
        in_valid=1;
        in_dst=5;
        repeat (2) begin #1 clk=1; #1 clk=0; end
        in_valid=0;
        repeat (119) begin #1 clk=1; #1 clk=0; end
        check_tail(1,1,1); // Older writer retires.
        check_tail(0,1,1); // Collective freeze.
        check_tail(1,0,1); // Output backpressure.
        check_tail(1,1,0); // Forward on the accepting edge.
        #1;
        if (pending!==0 || out_valid!==0) $fatal(1,"tail did not drain");
        $display("PASS checked=%0d stalls=%0d alias_tail=PASS",received,stalls);
    end
endmodule
