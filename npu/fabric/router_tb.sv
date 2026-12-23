`timescale 1ns/1ps
// Exercise every priority position and subset without peeking at router state.
// Fill both FIFO entries during a stall, including newly arriving contenders.
module router_tb #(parameter integer W=30);
    bit clk,rst_n;
    bit [4:0] iv,downstream;
    reg [W-1:0] data_i[0:4];
    wire [W-1:0] data_o[0:4];
    wire [4:0] ir,ov;
    wire empty;
    npu_xy #(.NODE(7),.W(W)) dut(.*);

    function automatic [W-1:0] packet(input integer port_id,source,seq);
        reg [5:0] id;
        begin
            case (port_id)
                0: id=7;
                1: id=6;
                2: id=8;
                3: id=1;
                default: id=13;
            endcase
            packet={W{seq[0]}} ^ ({W{1'b1}} << (W-source-1));
            packet[13:0]={seq[3:0],source[3:0],id};
        end
    endfunction

    task tick;
        begin #1 clk=1; #1 clk=0; #1; end
    endtask
    task check(input integer p,source,seq);
        begin
            if (ov!==(5'd1<<p) || data_o[p]!==packet(p,source,seq) || empty!==0)
                $fatal(1,"port=%0d expected input=%0d seq=%0d",p,source,seq);
        end
    endtask

    integer cases,accepted,first,prev,i;
    initial begin
        cases=0;
        accepted=0;
        for(integer p=0;p<5;p++) for(integer start=0;start<5;start++) begin
            for(integer mask=0;mask<32;mask++) begin
                rst_n=0;
                tick;
                if ({ov,ir,empty}!==11'd1) $fatal(1,"reset");
                rst_n=1;
                downstream='1;
                prev=(start+4)%5;
                iv=1<<prev;
                data_i[prev]=packet(p,prev,0);
                tick;
                check(p,prev,0);
                // Pop the seed and replace it on the same edge if requested.
                iv=mask[4:0];
                for(i=0;i<5;i++) data_i[i]=packet(p,i,1);
                tick;
                downstream='0;
                first=start;
                while(mask!=0 && !mask[first]) first=(first+1)%5;
                if (mask!=0) check(p,first,1);
                else if (ov!==0 || empty!==1) $fatal(1,"empty request set");
                if (ir!==5'b11111) $fatal(1,"no room for second entry");
                iv='1;
                for(i=0;i<5;i++) data_i[i]=packet(p,i,2);
                tick;
                iv=0;
                repeat(3) begin
                    check(p,first,mask[first] ? 1 : 2);
                    if (ir!==~mask[4:0]) $fatal(1,"FIFO ready");
                    tick;
                end
                downstream='1;
                // Every input now has a head. Only the original subset has a tail.
                for(integer round=0;round<2;round++) for(integer k=0;k<5;k++) begin
                    i=(first+k)%5;
                    if (!round || mask[i]) begin
                        check(p,i,round==0 && mask[i] ? 1 : 2);
                        tick;
                        accepted++;
                    end
                end
                if (empty!==1 || ov!==0) $fatal(1,"residual output");
                cases++;
            end
        end
        // Drop both resident entries and a locked grant on reset.
        downstream=0;
        iv='1;
        repeat(2) tick;
        if (ir!==0 || empty!==0) $fatal(1,"fill before reset");
        rst_n=0;
        tick;
        rst_n=1;
        iv=0;
        tick;
        if (empty!==1 || ov!==0 || ir!==5'b11111) $fatal(1,"reset leaked data");
        $display("PASS width=%0d cases=%0d drained=%0d",W,cases,accepted);
        $finish(0);
    end
endmodule
