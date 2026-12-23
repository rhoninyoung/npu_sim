`timescale 1ns/1ps
module array_tb #(parameter integer CORES=16);
    bit clk,rst_n,enable;
    always #5 clk=~clk;
    integer bf,blocks,cycles,reqs,beats,acks,conflicts,lsu,scatter,gather,overlap,fd,j,issued;
    reg [63:0] rom[0:CORES*256-1];
    reg [16:0] size[0:CORES-1];
    wire [CORES-1:0][16:0] words;
    wire [CORES-1:0][63:0] insn,decoded;
    wire [CORES-1:0][15:0] pc;
    wire [CORES-1:0][19:0] seq;
    wire [CORES-1:0] issue,halted,conflict;
    wire [CORES-1:0][2:0] spm_fire;
    wire [7:0][14:0] rd,wr;
    wire [7:0][1023:0] read_data,write_data;
    wire [7:0] we;
    wire fault,idle,done,mesh_stall;
    wire [35:0] read_fire,data_fire,ack_fire;
    reg [1023:0] shared[0:2047];
    wire [4095:0] no_operand[0:CORES-1];
    wire [8191:0] no_seed[0:CORES-1];
    for(genvar z=0;z<CORES;z=z+1) begin
        assign no_operand[z]=0;
        assign no_seed[z]=0;
    end
    npu_array #(.CORES(CORES)) dut(
        .panel(1'b0),.step(1'b1),.inject(1'b0),.clear_sum(1'b0),
        .partial_out(),.packed_out(),.retired(),.ring_read(1'b0),.ring_write(1'b0),.ring_addr(4'd0),
        .panel_a(no_operand),.panel_b(no_operand),.partial_in(no_seed),
        .clk,.rst_n,.enable,.bf16(bf[0]),.shared_blocks(blocks[16:0]),.words,.insn,
        .pc,.seq,.issue,.halted,.conflict,.spm_fire,.decoded,.read_index(rd),.write_index(wr),
        .read_data,.write_data,.we,.fault,.idle,.done,.mesh_stall,.read_fire,.data_fire,.ack_fire);
    // Passive taps only. Log every FP32 retirement before architectural reuse.
    integer mfd;
    for (genvar i=0;i<CORES;i=i+1) begin
        localparam integer NODE=7+6*(i/4)+(i%4);
        wire wb=dut.tiles[NODE].core.tile.compute.result_valid;
        wire [2:0] dst=dut.tiles[NODE].core.tile.compute.wb_dst;
        wire [8191:0] value=dut.tiles[NODE].core.tile.compute.result;
        wire [120:0] stages=dut.tiles[NODE].core.tile.compute.matrix.valid;
        always @(posedge clk) if (rst_n && enable && wb) begin
            if (done || ^{dst,value,stages}===1'bx) $fatal(1,"invalid or late writeback");
            $fdisplay(mfd,"%0d,%0d,%0d,%031h,%02048h",cycles,i,dst,stages,value);
        end
        assign words[i]=size[i];
        assign insn[i]=rom[i*256+pc[i]];
    end
    for (genvar s=0;s<8;s=s+1) begin
        assign read_data[s]=shared[s*256+rd[s]];
        always @(posedge clk) if (we[s]) begin
            if (wr[s]>=256) $fatal(1,"slice bounds");
            shared[s*256+wr[s]]<=write_data[s];
        end
    end
    reg [2:0] fired;
    integer active,peak_issue;
    initial begin
        if (!$value$plusargs("BF=%d",bf) || !$value$plusargs("BLOCKS=%d",blocks)) $fatal(1,"args");
        $readmemh("rom.hex",rom);
        $readmemh("sizes.hex",size);
        $readmemh("shared.hex",shared);
        mfd=$fopen("matrix.csv","w");
        if (mfd==0) $fatal(1,"cannot create matrix.csv");
        $fdisplay(mfd,"cycle,core,acc,stages,fp32");
        fd=$fopen("issue.csv","w");
        $fdisplay(fd,"cycle,core,seq,pc,word");
        reqs=0; beats=0; acks=0; cycles=0; issued=0; conflicts=0; overlap=0; peak_issue=0;
        lsu=0; scatter=0; gather=0; rst_n=0; enable=0;
        repeat(4) @(negedge clk);
        rst_n=1;
        @(negedge clk); enable=1;
        while(done!==1) begin
            @(posedge clk);
            if(fault!==0) $fatal(1,"fault cycle=%0d mask=%h pc=%h",cycles,dut.faults,pc);
            active=0;
            for(j=0;j<CORES;j=j+1) begin
                if (issue[j]) begin
                    $fdisplay(fd,"%0d,%0d,%0d,%0d,%016x",cycles,j,seq[j],pc[j],decoded[j]);
                    issued=issued+1;
                    active=active+1;
                end
                if(conflict[j]) conflicts=conflicts+1;
                fired=spm_fire[j];
                if(fired[0]) lsu=lsu+1;
                if(fired[1]) scatter=scatter+1;
                if(fired[2]) gather=gather+1;
                if(fired[0] && |fired[2:1]) overlap=overlap+1;
            end
            if (active>peak_issue) peak_issue=active;
            for(j=0;j<36;j=j+1) begin
                if (read_fire[j]) reqs=reqs+1;
                if (data_fire[j]) beats=beats+1;
                if (ack_fire[j]) acks=acks+1;
            end
            @(negedge clk);
            cycles=cycles+1;
            if (cycles>12000) $fatal(1,"timeout pc=%h issue=%0d req=%0d ack=%0d",pc,issued,reqs,acks);
        end
        repeat(4) begin
            @(negedge clk);
            if (done!==1 || idle!==1 || fault!==0 || |we || |issue || |read_fire || |data_fire || |ack_fire)
                $fatal(1,"not drained");
        end
        $fclose(fd); $fclose(mfd);
        $writememh("out.hex",shared);
        $display("ARRAY_PASS cycles=%0d issued=%0d req=%0d data=%0d ack=%0d lsu=%0d scatter=%0d gather=%0d overlap=%0d conflicts=%0d peak_issue=%0d",
                 cycles,issued,reqs,beats,acks,lsu,scatter,gather,overlap,conflicts,peak_issue);
        $finish;
    end
endmodule
