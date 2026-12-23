`timescale 1ns/1ps
module exp_tb;
    import npu_fp::*;
    logic [31:0] x,code;
    wire [31:0] y;
    reg clk=0;
    reg [4:0] phase;
    integer fd,output_fd,n,mode,i;
    npu_exp_lane dut(.*);
    initial begin
        fd=$fopen("input.txt","r");
        output_fd=$fopen("rtl.txt","w");
        if (!fd || !output_fd) $fatal(1,"missing VEXP trace files");
        i=0;
        while (!$feof(fd)) begin
            n=$fscanf(fd,"%d %h\n",mode,code);
            if (n!=2) $fatal(1,"VEXP input %0d",i);
            x=mode==2 ? code : widen(mode==1,code[15:0]);
            for (phase=0;phase<25;phase=phase+1'b1) begin
                #1 clk=1;
                #1 clk=0;
            end
            if ((^y)===1'bx) $fatal(1,"unknown VEXP result %h",x);
            $fdisplay(output_fd,"%h %h %h %h",x,y,narrow(0,y),narrow(1,y));
            i=i+1;
        end
        $fclose(output_fd);
        $display("PASS VEXP=%0d",i);
        $finish;
    end
endmodule
