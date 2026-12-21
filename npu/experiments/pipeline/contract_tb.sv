`timescale 1ns/1ps
// Exercise adapter-only preconditions without changing the baseline launch images.
module contract_tb;
    reg clk,rst_n;
    reg [2:0] valid,store;
    reg [2:0][17:0] addr;
    reg [2:0][255:0] wdata;
    wire [2:0] ready;
    wire [2:0][255:0] rdata;
    wire conflict,fault;
    m16_read_bridge #(.BLOCKS(3)) dut(.*);
    integer issued,returned,faults;
    task automatic tick;
        begin
            #2;
            if (rst_n && !fault) begin
                if (|(dut.take & ~store)) issued=issued+1;
                if (|(ready & ~store)) returned=returned+1;
            end
            #1 clk=1;
            #2 clk=0;
            #1;
        end
    endtask
    task automatic reset;
        begin
            rst_n=0; valid=0; store=0; addr=0; tick(); rst_n=1;
        end
    endtask
    task automatic reject;
        begin
            #1;
            if (fault!==1 || ready!==0 || dut.take!==0) $fatal(1,"fault was not contained");
            tick();
            faults=faults+1;
            reset();
        end
    endtask
    initial begin
        clk=0; wdata=0; issued=0; returned=0; faults=0;
        reset();
        valid=2; store=2;
        for (integer i=0; i<16; i=i+1) begin
            addr[1]=18'(i);
            wdata[1]={8{i}};
            #1;
            if (ready!==2 || fault!==0) $fatal(1,"initialization");
            tick();
        end
        valid=1; store=0; addr=0;
        #1;
        if (ready!==0) $fatal(1,"early LSU");
        tick();
        for (integer i=0; i<16; i=i+1) begin
            addr[0]=18'(i);
            #1;
            if (ready!==1 || rdata[0]!=={8{i}} || fault!==0) $fatal(1,"LSU %0d",i);
            tick();
        end
        valid=4; addr[2]=18'd12;
        #1;
        if (ready!==0) $fatal(1,"early DMA");
        tick();
        for (integer i=12; i<16; i=i+1) begin
            addr[2]=18'(i);
            #1;
            if (ready!==4 || rdata[2]!=={8{i}} || fault!==0) $fatal(1,"DMA %0d",i);
            tick();
        end
        valid=0; tick();
        if (issued!=20 || returned!=20 || (|dut.result)) $fatal(1,"unexpected lookahead");
        reset();
        valid=1; addr[0]=1; reject();     // misaligned block
        valid=4; addr[2]=5; reject();     // misaligned quarter
        valid=2; reject();                // attempted read on scatter port
        valid=4; store=4; reject();       // attempted write on gather port
        valid=1; addr[0]=48; reject();    // row outside three-block memory
        valid=1; tick(); addr[0]=1; reject(); // changed held address before response
        valid=1; tick(); tick(); valid=0; reject(); // abandoned block after first response
        valid=4; tick(); tick(); addr[2]=2; reject(); // skipped quarter
        if (faults!=8) $fatal(1,"missing negative control");
        $display("BRIDGE_PASS lsu_beats=16 dma_beats=4 faults=%0d",faults);
        $finish;
    end
endmodule
