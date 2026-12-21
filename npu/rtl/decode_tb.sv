`timescale 1ns/1ps
module decode_tb;
    reg [63:0] word;
    wire [7:0] op,d,a,b,ar,aw;
    wire [15:0] l,s,vr,vw;
    wire illegal, local_read, local_write;
    npu_decode dut(.*);
    reg bad,rd,wr;
    reg [15:0] e_vr,e_vw;
    reg [7:0] e_ar,e_aw;
    integer rows,fd,rc;
    initial begin
        fd=$fopen("decode.txt","r");
        if (!fd) $fatal(1,"cannot read vectors");
        rows=0;
        while (!$feof(fd)) begin
            rc=$fscanf(fd,"%h %h %h %h %h %h %h %h\n",word,bad,e_vr,e_vw,e_ar,e_aw,rd,wr);
            if (rc!=8) $fatal(1,"invalid vector");
            #1;
            if ({op,d,a,b,l,s} !== word || illegal !== bad ||
                (!bad && {vr,vw,ar,aw,local_read,local_write} !== {e_vr,e_vw,e_ar,e_aw,rd,wr}))
                $fatal(1,"decode mismatch word=%h row=%d",word,rows);
            rows=rows+1;
        end
        $fclose(fd);
        $display("DECODE_PASS rows=%0d",rows);
        $finish;
    end
endmodule
