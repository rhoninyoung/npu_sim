`timescale 1ns/1ps
module cluster_tb;
    bit clk,rst_n,start;
    always #5 clk=~clk;
    wire launch_ready,drain,abort,report,failed;
    wire [15:0] issued,halted,wait_stall,enabled,fault;
    wire [15:0][15:0] pc;
    wire [15:0][63:0] insn,decoded;
    wire [15:0][3:0] completed,busy;
    wire [15:0][16:0] lengths;
    reg [63:0] program_words [0:16*128-1];
    wire [35:0] read_in,read_ready,read_out,read_accept;
    wire [35:0] df_in,df_ready,df_out,df_accept;
    wire [35:0] ack_in,ack_ready,ack_out,ack_accept;
    wire [29:0] ri [0:35],ro [0:35],ai[0:35],ao[0:35];
    wire [1056:0] di[0:35],dout[0:35];
    wire [35:0] faults;
    integer time_count;
    reg [1023:0] shared [0:2047], private_spm [0:255];
    wire [35:0] idle_ep;
    wire idle_rd,idle_tx,idle_ack;
    wire idle=!(|busy) && (&idle_ep) && idle_rd && idle_tx && idle_ack;
    npu_cluster controller(
        .clk,.rst_n,.launch_valid(start),.external_quiescent(idle),.completion_ready(1'b1),
        .launch_mask(16'hffff),.program_words(lengths),.shared_blocks(17'd512),
        .imem_valid(16'hffff),.sink_ready(16'hffff),.imem_word(insn),.dma_done(completed),
        .v_pending(256'b0),.acc_pending(128'b0),.launch_ready,.draining(drain),.aborting(abort),
        .completion_valid(report),.failed,.active(enabled),.fault_mask(fault),.issue_valid(issued),
        .halted,.wait_stall,.pc,.decoded,.busy
    );
    npu_df #(.W(30)) requests(clk,rst_n,read_in,read_ready,ri,read_out,read_accept,ro,idle_rd);
    npu_df #(.W(1057)) payload(clk,rst_n,df_in,df_ready,di,df_out,df_accept,dout,idle_tx);
    npu_df #(.W(30)) responses(clk,rst_n,ack_in,ack_ready,ai,ack_out,ack_accept,ao,idle_ack);
    for (genvar t=0;t<36;t=t+1) begin : tiles
        localparam integer X=t%6,Y=t/6;
        if(Y>0 && Y<5 && X>0 && X<5) begin : core
            localparam integer C=(Y-1)*4+X-1;
            assign insn[C]=program_words[C*128+pc[C]];
            assign lengths[C]=17'd65;
            wire [63:0] w=decoded[C];
            wire [15:0] rd,wr;
            wire [1023:0] value;
            wire we;
            wire submit=issued[C] && (w[63:56]==1 || w[63:56]==2);
            assign ack_in[t]=0;
            assign ai[t]=0;
            assign read_accept[t]=0;
            // Deliberate core-side response backpressure, including the last beat.
            assign df_accept[t]=(time_count+3*C)%7<4;
            assign ack_accept[t]=(time_count+C)%4!=0;
            npu_ni #(.NODE(t)) ni(
                .clk,.rst_n,.submit,.store(w[63:56]==2),.token(w[49:48]),
                .local_addr(w[29:16]),.shared_addr(w[15:0]),.dma_done(completed[C]),
                .rd_valid(read_in[t]),.rd_ready(read_ready[t]),.rd_packet(ri[t]),
                .tx_valid(df_in[t]),.tx_ready(df_ready[t]),.tx_packet(di[t]),
                .rx_valid(df_out[t] && df_accept[t]),.rx_packet(dout[t]),
                .ack_valid(ack_out[t] && ack_accept[t]),.ack_packet(ao[t]),
                .local_rd(rd),.local_wr(wr),.local_in(private_spm[C*16+rd]),.local_out(value),
                .local_we(we),.protocol_fault(faults[t]),.idle(idle_ep[t]));
            always @(posedge clk) if (we) begin
                if(wr>=16) $fatal(1,"local address");
                private_spm[C*16+wr]<=value;
            end
        end else if(Y>0 && Y<5) begin : slice
            localparam integer S=(X==0 ? 0 : 4)+Y-1;
            wire [14:0] rd,wr;
            wire [1023:0] value;
            wire we;
            assign read_in[t]=0;
            assign ri[t]=0;
            assign ack_accept[t]=0;
            npu_slice #(.NODE(t)) slice_ctrl(
                .clk,.rst_n,.rd_valid(read_out[t]),.rd_ready(read_accept[t]),.rd_packet(ro[t]),
                .tx_valid(df_in[t]),.tx_ready(df_ready[t]),.tx_packet(di[t]),
                .rx_valid(df_out[t]),.rx_ready(df_accept[t]),.rx_packet(dout[t]),
                .ack_valid(ack_in[t]),.ack_ready(ack_ready[t]),.ack_packet(ai[t]),
                .read_index(rd),.write_index(wr),.read_data(shared[S*256+rd]),
                .write_data(value),.we,.protocol_fault(faults[t]),.idle(idle_ep[t]));
            always @(posedge clk) if (we) begin
                if(wr>=256) $fatal(1,"slice address");
                shared[S*256+wr]<=value;
            end
        end else begin : boundary
            assign read_in[t]=0;
            assign ri[t]=0;
            assign read_accept[t]=0;
            assign ack_in[t]=0;
            assign ai[t]=0;
            assign ack_accept[t]=0;
            assign df_in[t]=0;
            assign di[t]=0;
            assign df_accept[t]=0;
            assign faults[t]=0;
            assign idle_ep[t]=1;
        end
    end
    integer commits,requests_seen,responses_seen,data_seen,waits,j,fd,four;
    initial begin
        $readmemh("rom.hex",program_words);
        $readmemh("shared.hex",shared);
        fd=$fopen("issue.csv","w");
        rst_n=0; start=0; time_count=0; commits=0; requests_seen=0; responses_seen=0;
        data_seen=0; waits=0; four=0;
        repeat(4) @(negedge clk);
        rst_n=1;
        @(negedge clk);
        if(!launch_ready) $fatal(1,"launch not ready");
        start=1;
        @(negedge clk); start=0;
        while(!report) begin
            @(posedge clk);
            if (abort || failed || |fault || |faults) $fatal(1,"fault controller=%h NI=%h",fault,faults);
            for (j=0;j<16;j=j+1) begin
                if(issued[j]) begin
                    $fdisplay(fd,"%0d,%0d,%016x",j,pc[j],decoded[j]);
                    commits=commits+1;
                end
                if(wait_stall[j]) waits=waits+1;
            end
            if (&busy) four=four+1;
            for (j=0;j<36;j=j+1) begin
                if(read_out[j] && read_accept[j]) requests_seen=requests_seen+1;
                if(ack_out[j] && ack_accept[j]) responses_seen=responses_seen+1;
                if(df_out[j] && df_accept[j]) data_seen=data_seen+1;
            end
            @(negedge clk);
            time_count=time_count+1;
            if(time_count>3000) $fatal(1,"watchdog req=%0d ack=%0d data=%0d",requests_seen,responses_seen,data_seen);
        end
        repeat (4) begin
            @(negedge clk);
            if (idle!==1 || faults!==0 || |df_out || |ack_out || |read_out) $fatal(1,"residual activity");
        end
        if(failed || !idle || commits!=1040 || requests_seen!=256 || responses_seen!=256 ||
           data_seen!=2048 || waits==0 || four==0) $fatal(1,"drain or coverage");
        $fclose(fd);
        $writememh("out.hex",shared);
        $writememh("private.hex",private_spm);
        $display("CLUSTER_PASS cycles=%0d waits=%0d all_tokens_busy=%0d",time_count,waits,four);
        $finish;
    end
endmodule
