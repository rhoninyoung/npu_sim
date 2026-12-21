`timescale 1ns/1ps
module duel_tb #(parameter bit BLUE=0);
    reg clk,rst_n,launch_valid,external_quiescent,completion_ready;
    reg [15:0] launch_mask,imem_valid,sink_ready;
    reg [15:0][16:0] program_words;
    reg [16:0] shared_blocks;
    reg [15:0][63:0] imem_word;
    reg [15:0][3:0] raw_done;
    reg [15:0][3:0][51:0] returned_stamp;
    reg [15:0][15:0] v_pending;
    reg [15:0][7:0] acc_pending;
    wire [15:0][51:0] request_stamp;
    wire [15:0][3:0] guarded_done,dropped,drop_sticky;
    wire [15:0][3:0] dma_done=BLUE ? guarded_done : raw_done;
    wire launch_ready,draining,aborting,completion_valid,failed;
    wire [15:0] active,fault_mask,issue_valid,halted,wait_stall,operand_stall;
    wire [15:0][3:0] fault_cause,busy,complete;
    wire [15:0][15:0] pc;
    wire [15:0][19:0] seq;
    wire [15:0][63:0] decoded;
    m16_cluster dut(.*);
    // Red mode observes stamps as a passive monitor only. Its DUT receives
    // the unchanged 4-bit raw interface. Blue mode inserts just the guard.
    wire launch=launch_valid && launch_ready;
    m16_dma_guard guard(.*);
    localparam [63:0] DIN=64'h01000000_00000000, WAIT0=64'h03000000_00000000,
        HALT=64'hff000000_00000000, FILL=64'h3b000000_00000000;
    integer c,tick_no,which,seed,issued,early,wrong,filtered,valid_returns,stalls;
    integer due,duplicate,sends,fd,round_no;
    reg [51:0] first_stamp[0:15],current_stamp[0:15],prior_stamp[0:15];
    // One observed 16-bit lane. VFIL/VST place zero in local block 0,
    // genuine DMA_LD writes Shared[0]=1. A replayed doorbell writes no data.
    reg [15:0] scratch[0:15];
    reg [51:0] tag;
    reg [63:0] word;
    reg real_event,stale_event;
    task tick;
        begin #4;clk=1;#4;clk=0;end
    endtask
    task begin_job(input [15:0] mask,input [16:0] size);
        begin
            imem_valid=0; imem_word=0; sink_ready='1; raw_done=0; returned_stamp=0;
            launch_mask=mask; program_words={16{size}}; launch_valid=1; external_quiescent=1;
            #1; if (launch_ready!==1 || completion_valid!==0) $fatal(1,"launch");
            tick; launch_valid=0; external_quiescent=0;
            if (|busy || |complete || |pc || |seq || |drop_sticky || active!==mask)
                $fatal(1,"launch state");
        end
    endtask
    task finish_job(input expected_failure);
        begin
            raw_done=0; imem_valid=0;
            repeat (2) begin
                tick;
                if (draining!==1 || completion_valid!==0 || launch_ready!==0)
                    $fatal(1,"early drain");
            end
            external_quiescent=1;tick;tick;
            if (completion_valid!==1 || failed!==expected_failure || launch_ready!==0)
                $fatal(1,"report");
            completion_ready=1;tick;completion_ready=0;
            if (launch_ready!==1 || completion_valid!==0) $fatal(1,"rearm");
        end
    endtask
    task exercise(input integer scenario);
        begin
            which=scenario;
            begin_job(16'hffff,7);
            due=-1;duplicate=-1;sends=0;tick_no=0;
            issued=0;early=0;wrong=0;filtered=0;valid_returns=0;stalls=0;
            for (c=0;c<16;c=c+1) scratch[c]=16'hdead;
            while ((!draining || due>=0) && tick_no<150) begin
                real_event=(tick_no==due);
                stale_event=(tick_no==duplicate);
                imem_valid=draining ? 0 : ~halted;
                sink_ready={16{tick_no>0 && (tick_no+seed)%5!=0}};
                for (c=0;c<16;c=c+1) begin
                    case(pc[c])
                        0: word=FILL;
                        1: word=64'h40000000_00020004;
                        2: word=DIN | (64'(c%4)<<48);
                        3: word=WAIT0 | (64'(c%4)<<48);
                        4: word=64'h10010000_00000000;
                        5: word=64'h12000000_00000000;
                        6: word=HALT;
                        default: word=0;
                    endcase
                    imem_word[c]=word;
                    raw_done[c]=(real_event || stale_event) ? 4'b1<<(c%4) : 0;
                    tag=stale_event ? (which==1 ? first_stamp[c] : prior_stamp[c]) : current_stamp[c];
                    returned_stamp[c]={4{tag}};
                end
                #2;
                if (aborting!==0 || failed!==0) $fatal(1,"unexpected abort %d",which);
                if (|issue_valid && !(&issue_valid)) $fatal(1,"lost lockstep");
                if (issue_valid[0] && !sink_ready[0]) stalls=stalls+1;
                for (c=0;c<16;c=c+1) begin
                    if (BLUE && |dropped[c]) filtered=filtered+1;
                    if (stale_event) begin
                        if (tag==current_stamp[c] || !wait_stall[c]) $fatal(1,"wrong injection");
                        if (which==1 && tag[51:20]!=current_stamp[c][51:20]) $fatal(1,"loop epoch");
                        if (which==2 && tag[19:0]!=current_stamp[c][19:0]) $fatal(1,"restart seq");
                    end
                    if (issue_valid[c] && sink_ready[c]) begin
                        issued=issued+1;
                        if (decoded[c]!==imem_word[c]) $fatal(1,"word");
                        $fdisplay(fd,"I,%0d,%0d,%0d,%0d,%0d,%0d,%016h,%013h,%04h",
                            round_no,which,tick_no,c,seq[c],pc[c],decoded[c],request_stamp[c],scratch[c]);
                        case (pc[c])
                            2: begin
                                current_stamp[c]=request_stamp[c];
                                if (sends==0) first_stamp[c]=request_stamp[c];
                            end
                            3: if (due>=0) early=early+1;
                            4: if (scratch[c]!==16'h3c00) wrong=wrong+1;
                            5: scratch[c]=0;
                            default: ;
                        endcase
                    end
                    if (real_event || stale_event) begin
                        if (real_event) begin
                            scratch[c]=16'h3c00;
                            valid_returns=valid_returns+1;
                        end
                        $fdisplay(fd,"%s,%0d,%0d,%0d,%0d,%0d,%0d,%016h,%013h,%04h",
                            real_event ? "D":"R",round_no,which,tick_no,c,seq[c],pc[c],
                            {60'd0,dma_done[c]},tag,scratch[c]);
                    end
                end
                if (real_event) due=-1;
                if (issue_valid[0] && sink_ready[0] && pc[0]==2) begin
                    sends=sends+1;
                    due=tick_no+14+seed%4;
                    if (sends==2 && which!=0) duplicate=tick_no+2;
                end
                tick;tick_no=tick_no+1;
            end
            if (issued!=176 || sends!=2 || valid_returns!=32 || !draining || stalls==0)
                $fatal(1,"invalid scenario issued=%0d sends=%0d valid=%0d stalls=%0d",issued,sends,valid_returns,stalls);
            if (BLUE && which!=0 && !(|drop_sticky)) $fatal(1,"lost diagnostic");
            for (c=0;c<16;c=c+1) prior_stamp[c]=current_stamp[c];
            finish_job(0);
            $display("CASE round=%0d scenario=%0d issued=%0d valid=%0d early=%0d wrong=%0d filtered=%0d stalls=%0d",
                     round_no,which,issued,valid_returns,early,wrong,filtered,stalls);
        end
    endtask
    task negative(input integer mode);
        begin
            begin_job(3,3);
            imem_valid=3; imem_word[0]=DIN; imem_word[1]=DIN;
            if (mode==0) raw_done[0]=1; // allocation-edge response
            else begin
                #1;
                if (issue_valid!==3) $fatal(1,"initial allocation");
                returned_stamp[0]={4{request_stamp[0]}};
                returned_stamp[1]={4{request_stamp[1]}};
                tick;
                imem_word[0]=WAIT0;imem_word[1]=WAIT0;
                raw_done[0]=1;
                if (mode==1) imem_word[1]=0; // fault and completion same edge
                else begin
                    #1;
                    if (issue_valid!==0 || wait_stall!==3) $fatal(1,"completion bypass");
                    tick; // another done before WAIT is a duplicate
                end
            end
            #2;
            if (aborting!==1 || issue_valid!==0 || |dropped) $fatal(1,"fault suppression");
            tick;
            if (mode==1) begin
                if (fault_mask!==2 || fault_cause[1]!==3) $fatal(1,"format trap");
            end else if (fault_mask!==1 || fault_cause[0]!==1) $fatal(1,"completion trap");
            finish_job(1);
            $display("TRAP mode=%0d",mode);
        end
    endtask
    reg [51:0] stamps[0:3][0:15];
    task all_slots;
        integer slot;
        begin
            begin_job(16'hffff,9);
            imem_valid='1;
            for (slot=0;slot<4;slot=slot+1) begin
                word=DIN | (64'(slot)<<48) | (64'(slot)<<16);
                imem_word={16{word}};
                #1;
                if (issue_valid!==16'hffff) $fatal(1,"slot allocation");
                for (c=0;c<16;c=c+1) stamps[slot][c]=request_stamp[c];
                tick;
            end
            if (busy!==64'hffffffffffffffff) $fatal(1,"full occupancy");
            for (c=0;c<16;c=c+1)
                returned_stamp[c]={stamps[3][c],stamps[2][c],stamps[1][c],stamps[0][c]};
            raw_done='1;imem_word={16{WAIT0}};#1;
            if (|dropped || |issue_valid || wait_stall!==16'hffff) $fatal(1,"done bypass");
            tick;raw_done=0;sink_ready=0;tick;
            if (complete!==64'hffffffffffffffff || issue_valid!==16'hffff)
                $fatal(1,"lost backpressured completion");
            sink_ready='1;
            for (slot=0;slot<4;slot=slot+1) begin
                word=WAIT0 | (64'(slot)<<48);
                imem_word={16{word}};#1;
                if (issue_valid!==16'hffff) $fatal(1,"slot release");
                tick;
            end
            if (|complete || |busy) $fatal(1,"slot leak");
            imem_word={16{HALT}};tick;tick;
            if (halted!==16'hffff || |drop_sticky) $fatal(1,"halt");
            finish_job(0);
            $display("ALL_SLOTS_PASS simultaneous=64");
        end
    endtask
    initial begin
        fd=$fopen("events.csv","w");
        if (fd==0) $fatal(1,"open trace");
        $fdisplay(fd,"event,round,scenario,tick,core,seq,pc,word_or_done,stamp,lane");
        clk=0;rst_n=0;launch_valid=0;external_quiescent=0;completion_ready=0;
        raw_done=0;v_pending=0;acc_pending=0;imem_valid=0;sink_ready=0;imem_word=0;
        launch_mask=0;program_words=0;shared_blocks=1;returned_stamp=0;
        tick;tick;rst_n=1;
        negative(0);negative(1);negative(2);all_slots;
        for (round_no=0;round_no<5;round_no=round_no+1) begin
            seed=round_no;
            exercise(0);exercise(1);exercise(2);
        end
        $fclose(fd);
        $display("DONE blue=%0d",BLUE);
        $finish;
    end
endmodule
