`timescale 1ns/1ps
// Independent hardware fetch by PC. No dynamic trace or expected PC enters the DUT.
module replay_tb;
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
    npu_cluster dut(.*);
    reg [63:0] rom[0:1048575];
    reg [16:0] lengths[0:15];
    integer dma_due[0:63], v_due[0:255], acc_due[0:127];
    integer c,j,cycle,limit,seed,fd,op,d,nwait,npend,nstall,ndma,nissue;
    reg [15:0] temp, blocked;
    reg [15:0][63:0] previous;
    task tick;
        begin #5; clk=1; #5; clk=0; end
    endtask
    initial begin
        if (!$value$plusargs("SHARED=%d",shared_blocks) ||
            !$value$plusargs("LIMIT=%d",limit) || !$value$plusargs("SEED=%d",seed))
            $fatal(1,"missing replay options");
        $readmemh("program.hex",rom);
        $readmemh("sizes.hex",lengths);
        fd=$fopen("timeline.csv","w");
        if (!fd) $fatal(1,"cannot open trace");
        $fdisplay(fd,"cycle,core,seq,pc,word");
        clk=0; rst_n=0; launch_valid=0; launch_mask='1;
        imem_valid=0; imem_word=0; sink_ready=0; completion_ready=0;
        external_quiescent=1; dma_done=0; v_pending=0; acc_pending=0;
        nwait=0; npend=0; nstall=0; ndma=0; nissue=0; blocked=0;
        for (c=0;c<16;c=c+1) program_words[c]=lengths[c];
        for (j=0;j<64;j=j+1) dma_due[j]=-1;
        for (j=0;j<256;j=j+1) v_due[j]=-1;
        for (j=0;j<128;j=j+1) acc_due[j]=-1;
        tick; rst_n=1; launch_valid=1; #1;
        if (!launch_ready) $fatal(1,"launch refused");
        tick;
        launch_valid=0; external_quiescent=0; cycle=0;
        while (!draining && cycle < limit) begin
            imem_valid=~halted;
            for (c=0;c<16;c=c+1) if (!halted[c]) begin
                imem_word[c]=rom[c*65536+pc[c]];
                sink_ready[c]=((cycle+c*11+seed)%7 >= 2);
                temp=0;
                for (j=0;j<4;j=j+1) temp[j]=(dma_due[c*4+j]==cycle);
                dma_done[c]=temp[3:0];
                temp=0;
                for (j=0;j<16;j=j+1) temp[j]=(v_due[c*16+j]>cycle);
                v_pending[c]=temp;
                temp=0;
                for (j=0;j<8;j=j+1) temp[j]=(acc_due[c*8+j]>cycle);
                acc_pending[c]=temp[7:0];
            end
            #2;
            if (aborting) begin
                if (|issue_valid) $fatal(1,"issue on abort");
                tick;
                $display("TRAP mask=%04h causes=%016h",fault_mask,fault_cause);
                for (c=0;c<16;c=c+1) if (fault_mask[c])
                    $display("core=%0d seq=%0d pc=%0d word=%016h cause=%0d",
                        c,seq[c],pc[c],decoded[c],fault_cause[c]);
                $fatal(1,"program rejected");
            end
            for (c=0;c<16;c=c+1) begin
                if (blocked[c] && (!issue_valid[c] || previous[c] !== decoded[c]))
                    $fatal(1,"unstable backpressure core=%0d",c);
                if (wait_stall[c]) nwait=nwait+1;
                if (operand_stall[c]) npend=npend+1;
                if (issue_valid[c] && !sink_ready[c]) nstall=nstall+1;
                if (issue_valid[c] && sink_ready[c]) begin
                    if (decoded[c] !== imem_word[c] || ^decoded[c] === 1'bx)
                        $fatal(1,"corrupt command");
                    nissue=nissue+1;
                    $fdisplay(fd,"%0d,%0d,%0d,%0d,%016h",cycle,c,seq[c],pc[c],decoded[c]);
                    op=decoded[c]>>56; d=(decoded[c]>>48)&255;
                    if (op==1 || op==2) begin
                        ndma=ndma+1;
                        dma_due[c*4+d]=cycle+2+(seed+c+cycle+d)%6;
                    end
                    if (op==16 || op==34 || (op>=48 && op<=63))
                        v_due[c*16+d]=cycle+2+(seed+c+cycle)%4;
                    if (op==32 || op==33 || op==35)
                        acc_due[c*8+d]=cycle+3+(seed+c+cycle)%4;
                end
            end
            blocked=issue_valid & ~sink_ready;
            previous=decoded;
            tick; cycle=cycle+1;
        end
        $fclose(fd);
        if (!draining || !(&halted) || |busy || |complete) $fatal(1,"incomplete or timeout");
        tick; tick;
        if (completion_valid || !draining) $fatal(1,"premature completion");
        external_quiescent=1; tick; tick;
        if (!completion_valid || failed || launch_ready) $fatal(1,"report error");
        completion_ready=1; tick;
        if (!launch_ready || completion_valid) $fatal(1,"relaunch error");
        $display("REPLAY_PASS cycles=%0d issues=%0d dma=%0d wait_stall=%0d operand_stall=%0d sink_stall=%0d",
                 cycle,nissue,ndma,nwait,npend,nstall);
        $finish;
    end
endmodule
