`timescale 1ns/1ps
module mesh_tb #(parameter integer N=100, W=1052);
    bit clk,rst_n;
    always #5 clk=~clk;
    reg [35:0] inject,accept,held;
    wire [35:0] ready,eject;
    reg [W-1:0] data_i [0:35], previous [0:35], words [0:N-1];
    wire [W-1:0] data_o [0:35];
    wire idle;
    npu_df #(.W(W)) dut(clk,rst_n,inject,ready,data_i,eject,accept,data_o,idle);
    integer left[0:35],idx[0:35],ends[0:35];
    integer issued,commits,t,cycles,q,stalls,seed,f,ret,base,tag,port,expected_hops;
    reg [N-1:0] sent,done;
    reg [31:0] random_state;
    integer next_beat[0:((N+3)/4)-1];
    initial begin
        if (!$value$plusargs("SEED=%d",seed)) seed=1;
        random_state=seed;
        $readmemh("words.hex",words);
        f=$fopen("ranges.txt","r");
        for (q=0;q<36;q=q+1) begin
            ret=$fscanf(f,"%d %d",idx[q],ends[q]);
            if (ret!=2) $fatal(1,"bad input");
            left[q]=ends[q]-idx[q];
        end
        for(q=0;q<N/4;q=q+1) next_beat[q]=0;
        $fclose(f);
        rst_n=0; accept=0; inject=0; commits=0; issued=0; cycles=0; sent=0; done=0; stalls=0; held=0;
        repeat (3) @(negedge clk);
        rst_n=1;
        while (commits<N || cycles<10) begin
            for(t=0;t<36;t=t+1) begin
                random_state=random_state*1664525+1013904223;
                accept[t]=(seed==0 || (cycles>20 && random_state[31:30]!=0));
                inject[t]=(left[t]>0);
                if (left[t]>0) data_i[t]=words[idx[t]];
                else data_i[t]=0;
            end
            @(posedge clk);
            for (t=0;t<36;t=t+1) begin
                if (inject[t] && ready[t]) begin
                    if(data_i[t][11:6]!=t || data_i[t][5:0]>=36) $fatal(1,"invalid address");
                    sent[idx[t]]=1; idx[t]=idx[t]+1; left[t]=left[t]-1; issued=issued+1;
                end
                if (held[t] && (eject[t]!==1 || previous[t]!==data_o[t])) $fatal(1,"unstable stalled data");
                held[t]=eject[t] && !accept[t];
                if (held[t]) begin previous[t]=data_o[t]; stalls=stalls+1; end
                if (eject[t] && accept[t]) begin
                    tag=data_o[t][27:12];
                    if ((^tag)===1'bx || tag>=N || !sent[tag] || done[tag]) $fatal(1,"invalid tag");
                    if (data_o[t][5:0]!=t || data_o[t]!==words[tag]) $fatal(1,"route or payload");
                    if (tag%4!=next_beat[tag/4]) $fatal(1,"beat reorder");
                    next_beat[tag/4]=next_beat[tag/4]+1;
                    done[tag]=1;
                    commits=commits+1;
                end
            end
            cycles=cycles+1;
            if (cycles>10*N+200) $fatal(1,"deadlock or lost flit");
            @(negedge clk);
        end
        inject=0; accept='1;
        repeat (20) begin @(posedge clk); if (|eject) $fatal(1,"residual ejection"); end
        if (idle!==1 || issued!=N || commits!=N || !(&done) || (seed && !stalls)) $fatal(1,"coverage");
        $display("MESH_PASS flits=%0d cycles=%0d stalls=%0d",commits,cycles,stalls);
        $finish;
    end
endmodule
