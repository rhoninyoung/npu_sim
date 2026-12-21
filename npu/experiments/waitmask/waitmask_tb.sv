`timescale 1ns/1ps
module waitmask_tb;
    reg cmd_valid,cancel,sink_ready;
    reg [63:0] word;
    reg [3:0] busy,complete,dma_done;
    wire trap,issue_valid,fire;
    wire [3:0] publish,next_busy,next_complete;
    npu_wait_mask dut(.*);
    reg [14:0] expected;
    integer fd,rc,rows;
    initial begin
        fd=$fopen("vectors.txt","r");
        if (fd==0) $fatal(1,"no transition vectors");
        rows=0;
        while (!$feof(fd)) begin
            rc=$fscanf(fd,"%h %h %h %h %b %b %b %h\n",
                      word,busy,complete,dma_done,cmd_valid,cancel,sink_ready,expected);
            if (rc!=8) $fatal(1,"invalid stimulus");
            #1;
            if ({trap,issue_valid,fire,publish,next_busy,next_complete} !== expected)
                $fatal(1,"transition mismatch row=%0d word=%h",rows,word);
            rows=rows+1;
        end
        $fclose(fd);
        $display("WAITMASK_PASS rows=%0d",rows);
        $finish;
    end
endmodule
