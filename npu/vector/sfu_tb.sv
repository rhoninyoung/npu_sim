`timescale 1ns/1ps
module sfu_tb;
    import mesh16_vec_fp::*;
    logic [31:0] x,inv,root,rsqrt,r,t,v;
    integer fd,n,i;
    initial begin
        fd=$fopen("sfu.txt","r");
        if (!fd) $fatal(1,"missing sfu vectors");
        i=0;
        while (!$feof(fd)) begin
            n=$fscanf(fd,"%h %h %h %h\n",x,inv,root,rsqrt);
            if (n!=4) $fatal(1,"sfu vector %d",i);
            r=recip32(x);
            t=sqrt32(x);
            v=recip32(t);
            if ({r,t,v}!=={inv,root,rsqrt})
                $fatal(1,"sfu x=%h want=%h/%h/%h got=%h/%h/%h",x,inv,root,rsqrt,r,t,v);
            i=i+1;
        end
        $display("PASS sfu=%0d",i);
        $finish;
    end
endmodule
