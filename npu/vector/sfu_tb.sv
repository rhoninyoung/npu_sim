`timescale 1ns/1ps
// Check each rounding boundary on the actual iterative units.
module sfu_tb;
    reg clk=0;
    reg [5:0] phase;
    reg [31:0] x,inv,root,rsqrt;
    wire [31:0] r,v;
    npu_vec_sfu div(.clk,.phase,.rsqrt(1'b0),.x,.result(r));
    npu_vec_sfu both(.clk,.phase,.rsqrt(1'b1),.x,.result(v));
    integer fd,n,i;
    initial begin
        fd=$fopen("sfu.txt","r");
        if (!fd) $fatal(1,"missing sfu vectors");
        i=0;
        while (!$feof(fd)) begin
            n=$fscanf(fd,"%h %h %h %h\n",x,inv,root,rsqrt);
            if (n!=4) $fatal(1,"sfu vector %d",i);
            for (phase=0;phase<58;phase=phase+1'b1) begin
                #1 clk=1;
                #1 clk=0;
            end
            if ({r,both.arg,v}!=={inv,root,rsqrt})
                $fatal(1,"sfu x=%h want=%h/%h/%h got=%h/%h/%h",x,inv,root,rsqrt,r,both.arg,v);
            i=i+1;
        end
        $display("PASS sfu=%0d",i);
        $finish;
    end
endmodule
