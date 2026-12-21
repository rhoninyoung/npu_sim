`timescale 1ns/1ps
// The small last sequence tests exhaustion on both sides of the architectural limit.
module control_tb;
    reg clk, rst_n, launch_valid, external_quiescent, completion_ready;
    reg [15:0] launch_mask, imem_valid, sink_ready;
    reg [15:0][16:0] program_words;
    reg [16:0] shared_blocks;
    reg [15:0][63:0] imem_word;
    reg [15:0][3:0] dma_done;
    reg [15:0][15:0] v_pending;
    reg [15:0][7:0] acc_pending;
    wire launch_ready, draining, aborting, completion_valid, failed;
    wire [15:0] active, fault_mask, issue_valid, halted, wait_stall, operand_stall;
    wire [15:0][3:0] fault_cause, busy, complete;
    wire [15:0][15:0] pc;
    wire [15:0][19:0] seq;
    wire [15:0][63:0] decoded;
    m16_cluster #(.LAST_SEQ(7)) dut(.*);
    localparam [63:0] LOAD0=64'h01000000_00000000, LOAD1=64'h01010000_00010000,
        WAIT0=64'h03000000_00000000, WAIT1=64'h03010000_00000000,
        LDS=64'h10000000_00000000, MMZ=64'h20000000_00000000,
        STS=64'h11000000_00010000, FILL=64'h3b000000_7fc0ffff,
        EXIT=64'hff000000_00000000;
    integer i, launches;
    task tick;
        begin #5; clk=1; #5; clk=0; end
    endtask
    task launch(input [15:0] mask, input [16:0] size, input [16:0] shared);
        begin
            imem_valid=0; sink_ready='1; dma_done=0; v_pending=0; acc_pending=0;
            external_quiescent=1; launch_valid=1; launch_mask=mask;
            program_words={16{size}}; shared_blocks=shared; #1;
            if (!launch_ready || completion_valid) $fatal(1,"invalid launch handshake");
            tick; launches=launches+1;
            // Invalidate the descriptor bus after acceptance.
            launch_valid=0; launch_mask=0; program_words=0; shared_blocks=0;
            external_quiescent=0; #1;
            if (active !== mask || |busy || |complete || |seq || |pc || |halted || launch_ready)
                $fatal(1,"incorrect launch state");
        end
    endtask
    task issue0(input [63:0] word,input [3:0] done,input ready,input valid);
        begin
            imem_valid=1; imem_word[0]=word; sink_ready[0]=ready; dma_done[0]=done; #1;
            if (aborting || issue_valid !== {15'b0,valid})
                $fatal(1,"core0 mismatch word=%h launch=%d pc=%d",word,launches,pc[0]);
            tick;
            imem_valid=0; dma_done=0;
        end
    endtask
    task report(input error,input [15:0] mask);
        begin
            repeat (2) begin
                tick;
                if (!draining || aborting!==error || failed!==error || completion_valid ||
                    |issue_valid || fault_mask!==mask) $fatal(1,"drain handshake");
            end
            external_quiescent=1; tick;
            repeat (2) begin
                tick;
                if (draining || !completion_valid || failed!==error || launch_ready ||
                    fault_mask!==mask) $fatal(1,"report handshake");
            end
            completion_ready=1; tick; completion_ready=0;
            if (!launch_ready || completion_valid || failed || |fault_mask || |fault_cause)
                $fatal(1,"report did not retire");
        end
    endtask
    task trap0(input [63:0] word,input [3:0] done,input [3:0] code);
        begin
            imem_valid=1; imem_word[0]=word; dma_done[0]=done; #1;
            if (!aborting || |issue_valid) $fatal(1,"missing abort launch=%0d",launches);
            tick;
            if (fault_cause[0]!==code || !failed) $fatal(1,"trap cause launch=%0d",launches);
            imem_valid=0; dma_done=0; report(1,1);
        end
    endtask
    initial begin
        launches=0; clk=0; rst_n=0; launch_valid=0; external_quiescent=0;
        completion_ready=0; launch_mask=0; imem_valid=0; imem_word=0;
        program_words=0; shared_blocks=0; sink_ready=0; dma_done=0; v_pending=0; acc_pending=0;
        tick; rst_n=1; tick;
        if (launch_ready) $fatal(1,"accepted before external quiet");
        launch(1,8,1);
        repeat (2) issue0(LOAD0,0,0,1);
        if (|busy || |pc || |seq) $fatal(1,"claimed on blocked sink");
        issue0(LOAD0,0,1,1); issue0(LOAD1,0,1,1);
        if (busy[0]!==3) $fatal(1,"two shared readers should coexist");
        issue0(WAIT1,2,1,0);
        if (complete[0]!==2 || busy[0]!==3 || pc[0]!==2) $fatal(1,"bypassed DMA completion");
        issue0(WAIT1,0,0,1);
        if (complete[0]!==2 || busy[0]!==3 || pc[0]!==2) $fatal(1,"released blocked WAIT");
        issue0(WAIT1,1,1,1);
        if (complete[0]!==1 || busy[0]!==1) $fatal(1,"lost another token completion");
        issue0(WAIT0,0,1,1);
        // No fetch valid. An apparently illegal bus value must not execute or fault.
        imem_word=0; tick;
        if (pc[0]!==4 || |busy || |complete || draining) $fatal(1,"fetch bubble");
        issue0(LDS,0,1,1); v_pending[0]=1;
        issue0(MMZ,0,1,0); v_pending[0]=0; issue0(MMZ,0,1,1);
        acc_pending[0]=1; issue0(STS,0,1,0); acc_pending[0]=0; issue0(STS,0,1,1);
        issue0(EXIT,0,1,1); tick; report(0,0);
        launch(1,2,65536); trap0(LDS,0,9); // no stale local authorization
        launch(1,2,65536); trap0(MMZ,0,9);
        launch(1,2,65536); trap0(STS,0,9);
        launch(1,2,65536); trap0(FILL,1,1);
        launch(1,3,65536); issue0(LOAD0,0,1,1); issue0(WAIT0,1,1,0); trap0(WAIT0,1,1);
        launch(1,3,65536); issue0(LOAD0,0,1,1);
        dma_done[0]=1; tick; dma_done=0; trap0(LDS,0,8); // done alone does not release
        launch(1,3,65536); issue0(LOAD0,0,1,1); issue0(LOAD1,0,1,1); trap0(EXIT,3,7);
        launch(1,0,65536); trap0(EXIT,0,2);
        launch(1,65537,1); trap0(EXIT,0,2);
        launch(1,1,0); trap0(EXIT,0,2);
        launch(1,1,65537); trap0(EXIT,0,2);
        launch(0,1,1); report(1,0);
        // Simultaneous faults must squash another valid command on the same edge.
        launch(16'h8003,1,1);
        imem_valid='1; imem_word[0]=EXIT; imem_word[1]=0; imem_word[15]=FILL; #1;
        if (!aborting || |issue_valid) $fatal(1,"global cancellation");
        tick;
        if (|halted || fault_cause[1]!==3 || fault_cause[15]!==4) $fatal(1,"parallel trap");
        report(1,16'h8002);
        launch(1,3,65536);
        issue0(64'h40000000_00060001,0,1,1);
        for (i=1;i<=6;i=i+1) begin
            if (pc[0]!==1 || seq[0]!==i) $fatal(1,"LOOP off by one");
            if (i==2) begin v_pending[0]=1; issue0(FILL,0,1,0); v_pending=0; end
            issue0(FILL,0,1,1);
        end
        v_pending[0]=1; issue0(EXIT,0,1,0); v_pending=0;
        issue0(EXIT,0,1,1); tick; report(0,0);
        launch(1,3,65536);
        issue0(64'h40000000_00070001,0,1,1);
        repeat (6) issue0(FILL,0,1,1);
        trap0(FILL,0,5);
        launch(1,3,65536); issue0(LOAD0,0,1,1);
        rst_n=0; tick; rst_n=1; tick;
        if (launch_ready || |busy || |complete || |active || completion_valid)
            $fatal(1,"reset while busy");
        launch(1,3,65536); issue0(LOAD0,0,1,1);
        issue0(WAIT0,1,1,0); issue0(WAIT0,0,1,1); issue0(EXIT,0,1,1);
        tick; report(0,0);
        $display("CONTROL_PASS launches=%0d",launches);
        $finish;
    end
endmodule
