`timescale 1ns/1ps
// Functional integration. Reuse one RTL controller and matrix tile for disjoint
// per-core command streams. Stores/loads are visible at the accepting edge of
// WAIT. Synthetic scheduling below is deliberately independent of CModel.
module system_tb #(
    parameter integer BLOCKS=1,
    parameter integer K_PAR=1
);
    import mesh16_fp::*;
    localparam integer STEPS=16/K_PAR;
    reg clk,rst_n,enable,imem_valid,sink_ready;
    reg [16:0] words;
    reg [63:0] imem_word;
    reg [3:0] dma_done;
    reg [7:0] acc_pending;
    reg [15:0] v_pending;
    wire [3:0] busy,complete,cause;
    wire [15:0] pc;
    wire [19:0] seq;
    wire [63:0] decoded;
    wire halted,issue_valid,wait_stall,operand_stall;
    m16_core_ctrl ctrl(
        .clk,.rst_n,.enable,.cancel(1'b0),.words,.shared_blocks(17'(BLOCKS)),
        .imem_valid,.imem_word,.dma_done,.v_pending,.acc_pending,.sink_ready,
        .pc,.seq,.halted,.busy,.complete,.decoded,.issue_valid,.wait_stall,.operand_stall,.cause
    );
    reg in_bf16,in_valid,in_zero,out_ready;
    reg [K_PAR*512-1:0] in_a,in_b;
    reg [8191:0] in_acc;
    wire in_ready,out_valid,out_bf16;
    wire [8191:0] out_acc;
    wire [4095:0] out_store;
    mesh16_fp_tile #(.K_PAR(K_PAR)) tile(
        .clk,.rst_n,.in_bf16,.in_zero,.in_valid,.in_ready,.in_a,.in_b,.in_acc,
        .out_valid,.out_ready,.out_bf16,.out_acc,.out_store
    );

    reg vec_request,vec_ready;
    reg [8191:0] vec_a,vec_b;
    reg [63:0] vec_word;
    wire vec_accept,vec_response,vec_illegal;
    wire [8191:0] vec_data;
    wire [3:0] vec_dst;
    mesh16_vector vec(
        .clk,.rst_n,.in_bf16,.in_valid(vec_request),.in_ready(vec_accept),
        .in_word(vec_word),.in_a(vec_a),.in_b(vec_b),.out_valid(vec_response),
        .out_ready(vec_ready),.out_illegal(vec_illegal),.out_dst(vec_dst),.out_data(vec_data)
    );

    // Memories and transfers are behavioral. In each 512 B block lane i is
    // stored at bytes [2*i, 2*i+1], little endian. No golden data is loaded.
    reg [63:0] rom[0:1048575];
    reg [16:0] lengths[0:15];
    reg [4095:0] shared_ram[0:BLOCKS-1], core_ram[0:16383], parcel[0:3];
    reg [8191:0] vlm[0:15],acc[0:7];
    integer due[0:3],dst_block[0:3];
    reg [3:0] store,live;
    reg [4095:0] raw;
    reg [8191:0] value,src;
    reg running,clear_acc;
    reg [8191:0] left,right,seed;
    integer dest,beat,origin,step,i,j,k,c,t,core_tick,limit;
    integer issued,outputs,launches,dmas,beats,in_bubbles,out_stalls,waits,acc_stalls;
    integer op,d,a,b,l,s;
    integer trace,effects,mma,ram_out,vector_log;
    integer vec_dest,vec_origin,vec_count,vec_writes,vec_backpressure,operand_stalls;
    reg vec_active;
    task tick;
        begin #5; clk=1; #5; clk=0; end
    endtask
    task effect(input string what,input integer index);
        $fdisplay(effects,"%0d,%0d,%s,%0d",c,seq,what,index);
    endtask

    // Source snapshots are taken only at controller issue. The producer of a
    // pending matrix result can overlap a later write to the same VLM operand.
    task execute;
        begin
            if (decoded !== imem_word || ^decoded === 1'bx) $fatal(1,"invalid command bus");
            $fdisplay(trace,"%0d,%0d,%0d,%016h",c,seq,pc,decoded);
            issued=issued+1;
            d=decoded[55:48]; a=decoded[47:40]; b=decoded[39:32];
            l=decoded[31:16]; s=decoded[15:0];
            case (op)
                1,2: begin
                    if (live[d] || s>=BLOCKS) $fatal(1,"invalid transfer");
                    store[d]=(op==2);
                    parcel[d]=(op==2) ? core_ram[l] : shared_ram[s];
                    dst_block[d]=(op==2) ? s : l;
                    due[d]=core_tick+3+(core_tick+d*3+c)%7;
                    live[d]=1;
                    dmas=dmas+1;
                    if (op==2) effect("dma_store",s);
                    else effect("dma_load",s);
                end
                3: begin
                    if (!live[d] || !complete[d] || due[d]>=core_tick)
                        $fatal(1,"unregistered DMA completion");
                    if (store[d]) begin
                        shared_ram[dst_block[d]]=parcel[d];
                        effect("publish_shared",dst_block[d]);
                    end else begin
                        core_ram[dst_block[d]]=parcel[d];
                        effect("publish_local",dst_block[d]);
                    end
                    live[d]=0;
                end
                16: begin
                    raw=core_ram[l];
                    for (i=0;i<256;i=i+1) value[i*32+:32]=widen(in_bf16,raw[i*16+:16]);
                    vlm[d]=value;
                    effect("vlm",d);
                end
                17,18: begin
                    src=(op==17) ? acc[d] : vlm[d];
                    for (i=0;i<256;i=i+1) raw[i*16+:16]=narrow(in_bf16,src[i*32+:32]);
                    core_ram[l]=raw;
                    effect("write_local",l);
                end
                32,33: begin
                    if (running) $fatal(1,"MMA slot occupied");
                    left=vlm[a]; right=vlm[b]; dest=d;
                    clear_acc=(op==32); seed=clear_acc ? 8192'd0 : acc[d];
                    if ((^left === 1'bx) || (^right === 1'bx) || (^seed === 1'bx))
                        $fatal(1,"uninitialized matrix operand");
                    running=1; beat=0; launches=launches+1; origin=seq;
                    effect("acc",d);
                end
                34: begin vlm[d]=acc[a]; effect("vlm",d); end
                35: begin acc[d]=vlm[a]; effect("acc",d); end
                48,49,50,51,52,54,55,56,57,58,59,60,61,62,63: begin
                    if (vec_active || vec_accept !== 1'b1) $fatal(1,"vector slot occupied");
                    vec_a=(op==59) ? 8192'd0 : vlm[a];
                    vec_b=(op<=52) ? vlm[b] : 8192'd0;
                    if ((^vec_a === 1'bx) || (^vec_b === 1'bx))
                        $fatal(1,"uninitialized vector operand");
                    vec_active=1; vec_dest=d; vec_origin=seq; vec_word=decoded;
                    vec_request=1; vec_count=vec_count+1;
                    effect("vlm",d);
                end
                64: effect("loop_trip_count",l);
                255: effect("exit",0);
                default: $fatal(1,"unsupported opcode %h",op);
            endcase
        end
    endtask

    initial begin
        if (!$value$plusargs("BF=%d",in_bf16) || !$value$plusargs("LIMIT=%d",limit))
            $fatal(1,"missing arguments");
        $readmemh("program.hex",rom);
        $readmemh("sizes.hex",lengths);
        $readmemh("input.hex",shared_ram);
        trace=$fopen("trace.csv","w"); effects=$fopen("effects.csv","w");
        mma=$fopen("matrix.csv","w"); ram_out=$fopen("output.hex","w");
        vector_log=$fopen("vector.csv","w");
        if (!trace || !effects || !mma || !ram_out || !vector_log) $fatal(1,"cannot create outputs");
        $fdisplay(trace,"core,seq,pc,word");
        $fdisplay(vector_log,"core,seq,writeback_cycle,vlm,lane0_fp32");
        $fdisplay(effects,"core,seq,event,index");
        $fdisplay(mma,"core,seq,writeback_cycle,acc,lane0_fp32,lane0_store");
        clk=0; step=0; issued=0; outputs=0; launches=0; dmas=0; beats=0;
        in_bubbles=0; out_stalls=0; waits=0; acc_stalls=0;
        vec_count=0; vec_writes=0; vec_backpressure=0; operand_stalls=0;
        vec_a=0; vec_b=0; vec_word=0;
        in_a=0; in_b=0; in_acc=0; in_zero=0; imem_word=0;
        for (c=0;c<16;c=c+1) begin
            rst_n=0; enable=0; imem_valid=0; sink_ready=0; dma_done=0;
            live=0; acc_pending=0; v_pending=0; running=0; in_valid=0; out_ready=0;
            vec_active=0; vec_dest=0; vec_ready=0; vec_request=0;
            core_tick=0; beat=0; dest=0; clear_acc=0; seed=0;
            words=lengths[c];
            for (i=0;i<16;i=i+1) vlm[i]='x;
            for (i=0;i<8;i=i+1) acc[i]='x;
            tick; rst_n=1; enable=1; imem_valid=1;
            while (!halted && core_tick<limit) begin
                if (busy !== live) $fatal(1,"DMA ownership mismatch");
                imem_word=rom[c*65536+pc];
                op=imem_word[63:56];
                sink_ready=(core_tick+c)%7 != 0 && !(running && (op==32 || op==33))
                           && !(vec_active && op>=48 && op<=63);
                vec_request=0;
                vec_ready=(core_tick+c)%4!=1;
                v_pending=vec_active ? (16'b1<<vec_dest) : 0;
                for (t=0;t<4;t=t+1) dma_done[t]=live[t] && due[t]==core_tick;
                acc_pending=running ? (8'b1<<dest) : 0;
                in_valid=running && beat<STEPS && ((core_tick+c)%9!=1);
                out_ready=((core_tick+3*c)%5!=3);
                if (running && beat<STEPS) begin
                    if (!in_valid) in_bubbles=in_bubbles+1;
                    in_zero=clear_acc; in_acc=seed;
                    for (j=0;j<K_PAR;j=j+1) begin
                        k=beat*K_PAR+j;
                        for (i=0;i<16;i=i+1) begin
                            in_a[32*(16*j+i)+:32]=left[32*(16*i+k)+:32];
                            in_b[32*(16*j+i)+:32]=right[32*(16*k+i)+:32];
                        end
                    end
                end
                #2;
                if (cause !== 0) $fatal(1,"core %d pc %d cause %d",c,pc,cause);
                if (wait_stall) waits=waits+1;
                if (operand_stall) begin
                    operand_stalls=operand_stalls+1;
                    if (|((ctrl.ar | ctrl.aw) & acc_pending) || (op==255 && |acc_pending))
                        acc_stalls=acc_stalls+1;
                end
                if (vec_response && !vec_ready) vec_backpressure=vec_backpressure+1;
                if (vec_response && vec_ready) begin
                    if (!vec_active || vec_illegal !== 0 || vec_dst !== vec_dest || ^vec_data === 1'bx)
                        $fatal(1,"invalid vector result");
                    vlm[vec_dest]=vec_data;
                    vec_active=0; vec_writes=vec_writes+1;
                    $fdisplay(vector_log,"%0d,%0d,%0d,%0d,%08h",
                              c,vec_origin,core_tick,vec_dest,vec_data[31:0]);
                end
                if (out_valid !== (running && beat==STEPS))
                    $fatal(1,"tile output protocol");
                if (out_valid && !out_ready) out_stalls=out_stalls+1;
                if (out_valid && out_ready) begin
                    if (out_bf16 !== in_bf16 || ^out_acc === 1'bx || ^out_store === 1'bx)
                        $fatal(1,"tile output invalid");
                    acc[dest]=out_acc; running=0; outputs=outputs+1;
                    $fdisplay(mma,"%0d,%0d,%0d,%0d,%08h,%04h",
                              c,origin,core_tick,dest,out_acc[31:0],out_store[15:0]);
                end
                if (in_valid && in_ready) begin beat=beat+1; beats=beats+1; end
                if (issue_valid && sink_ready) execute;
                tick; core_tick=core_tick+1; step=step+1;
            end
            if (!halted || |busy || |complete || |live || running || out_valid || vec_active || vec_response)
                $fatal(1,"timeout or incomplete core %0d",c);
            $display("CORE_DONE core=%0d cycles=%0d",c,core_tick);
        end
        if (vec_count!=vec_writes) $fatal(1,"missing vector result");
        if (outputs!=launches || beats!=STEPS*outputs) $fatal(1,"missing matrix result");
        for (i=0;i<BLOCKS;i=i+1) begin
            if (^shared_ram[i] === 1'bx) $fatal(1,"invalid Shared data block %0d",i);
            $fdisplay(ram_out,"%01024h",shared_ram[i]);
        end
        $fclose(ram_out); $fclose(trace); $fclose(effects); $fclose(mma); $fclose(vector_log);
        $display("SYSTEM_PASS cycles=%0d issued=%0d matrix=%0d beats=%0d dma=%0d bubbles=%0d out_stalls=%0d wait_stalls=%0d acc_stalls=%0d vector=%0d vec_stalls=%0d operand_stalls=%0d",
                 step,issued,outputs,beats,dmas,in_bubbles,out_stalls,waits,acc_stalls,vec_count,vec_backpressure,operand_stalls);
        $finish;
    end
endmodule
