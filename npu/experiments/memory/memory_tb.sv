`timescale 1ns/1ps
module memory_tb;
    localparam integer BLOCKS=32;
    reg clk, rst_n, blue, measured;
    reg [2:0] valid, store, sink;
    reg [2:0][17:0] addr;
    reg [2:0][255:0] wdata;
    reg [2:0] want_ready, want_rsp;
    reg [2:0][17:0] want_addr;
    reg [2:0][255:0] want_data;
    reg want_conflict, want_fault;
    reg ignore_stall, flip_bit;
    integer test_id, vector_id, fd, out, n;
    wire [2:0] rready, bready, bvalid;
    wire [2:0][17:0] baddr;
    wire [2:0][255:0] rdata, bdata;
    wire rconflict, rfault, bconflict, bfault;
    m16_local #(.BLOCKS(BLOCKS)) red_dut(
        .clk,.rst_n(rst_n && !blue),.valid,.store,.addr,.wdata,
        .ready(rready),.rdata,.conflict(rconflict),.fault(rfault));
    m16_local_pipe #(.BLOCKS(BLOCKS)) blue_dut(
        .clk,.rst_n(rst_n && blue),.valid,.store,.addr,.wdata,.ready(bready),
        .rsp_valid(bvalid),.rsp_ready(ignore_stall ? 3'b111 : sink),
        .rsp_addr(baddr),.rdata(bdata),.conflict(bconflict),.fault(bfault));
    wire [2:0] ready = blue ? bready : rready;
    wire [2:0] rsp = blue ? bvalid : (rready & ~store);
    wire [2:0][17:0] response_addr = blue ? baddr : addr;
    wire [2:0][255:0] response_data = blue ? (bdata ^ (flip_bit ? 768'd1 : 768'd0)) : rdata;
    wire conflict = blue ? bconflict : rconflict;
    wire fault = blue ? bfault : rfault;
    initial begin
        clk=0;
        vector_id=0;
        ignore_stall=$test$plusargs("IGNORE_STALL");
        flip_bit=$test$plusargs("FLIP_BIT");
        fd=$fopen("vectors.txt","r");
        out=$fopen("trace.csv","w");
        if (fd==0 || out==0) $fatal(1,"files");
        $fdisplay(out,"case_id,blue,ready,store,rsp_valid,rsp_ready,conflict,fault");
        while (!$feof(fd)) begin
            n=$fscanf(fd,"%d %h %h %h %h %h %h %h %h %h %h %h %h %h %h\n",
                test_id,blue,measured,rst_n,valid,store,addr,wdata,sink,
                want_ready,want_rsp,want_addr,want_data,want_conflict,want_fault);
            if (n!=15) $fatal(1,"parse %0d",vector_id);
            #3;
            if (ready!==want_ready || rsp!==want_rsp || conflict!==want_conflict || fault!==want_fault)
                $fatal(1,"CONTROL_MISMATCH vector=%0d test=%0d ready=%b/%b rsp=%b/%b",
                       vector_id,test_id,ready,want_ready,rsp,want_rsp);
            for (integer p=0; p<3; p=p+1)
                if (rsp[p] && (response_addr[p]!==want_addr[p] || response_data[p]!==want_data[p]))
                    $fatal(1,"RESPONSE_MISMATCH vector=%0d test=%0d p=%0d",vector_id,test_id,p);
            if (measured)
                $fdisplay(out,"%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                          test_id,blue,ready,store,rsp,sink,conflict,fault);
            #2 clk=1;
            #5 clk=0;
            vector_id=vector_id+1;
        end
        $fclose(fd);
        $fclose(out);
        $display("MEMORY_PASS vectors=%0d",vector_id);
        $finish;
    end
endmodule
