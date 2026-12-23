`timescale 1ns/1ps
module fabric_pair_tb;
    bit clk,rst_n,issue;
    bit [63:0] decoded;
    bit [2:0] ready;
    bit [2:0][4:0] iv,downstream;
    bit [4:0][29:0] rd_i,ack_i;
    bit [4:0][1056:0] data_i;
    wire [2:0][4:0] ir,ov;
    wire [4:0][29:0] rd_o,ack_o;
    wire [4:0][1056:0] data_o;
    wire [17:0] write_addr,read_addr;
    wire [255:0] write_data;
    wire [1:0] req;
    wire [3:0] done;
    wire [14:0] read_index,write_index;
    wire [1023:0] shared_out;
    wire we,fault,idle;
    reg [4095:0] block_in,buffer;
    wire [255:0] response=buffer[read_addr[3:0]*256+:256];
    wire [1023:0] shared_in=block_in[read_index[1:0]*1024+:1024];
    fabric_pair dut(.*);

    task tick;
        begin #1 clk=1; #1 clk=0; #1; end
    endtask

    integer writes,reads,beats,stalls;
    task dma(input bit store);
        begin
            // Blocks 0 and 9 both map to slice 6. Local block 3 starts at 48.
            decoded=store ? 64'h0202_0000_0003_0009 : 64'h0101_0000_0003_0000;
            issue=1;
            tick;
            issue=0;
            for(integer t=0;t<150;t++) begin
                ready=t%3==0 ? 3'b000 : 3'b110;
                #1;
                if (fault!==0 || ov!==0 || idle!==0) $fatal(1,"misroute, fault or premature idle");
                if (|req && !ready[1]) stalls++;
                if (we) begin
                    if (!store || beats>=4 || write_index!==4+beats ||
                            shared_out!==block_in[beats*1024+:1024]) $fatal(1,"Shared write");
                    beats++;
                end
                if (req[0] && ready[1]) begin
                    if (store || writes>=16 || write_addr!==48+writes ||
                            write_data!==block_in[writes*256+:256]) $fatal(1,"unpack");
                    buffer[writes*256+:256]=write_data;
                    writes++;
                end
                if (req[1] && ready[2]) begin
                    if (!store || reads>=16 || read_addr!==48+reads) $fatal(1,"pack");
                    reads++;
                end
                if (!store && done!==(writes==16 ? 4'b0010 : 4'b0000)) $fatal(1,"load completion");
                if (done!==0) begin
                    if (store && (done!==4'b0100 || reads!=16 || beats!=4)) $fatal(1,"store completion");
                    tick;
                    if (idle!==1 || fault!==0 || done!==0) $fatal(1,"drain");
                    disable dma;
                end
                tick;
            end
            $fatal(1,"DMA timeout");
        end
    endtask

    initial begin
        tick;
        rst_n=1;
        // East of 7 to north of 6 traverses both routers on every plane.
        // Hold all three ejections before releasing the neighbor.
        rd_i[4]={24'hde1234,6'd0};
        ack_i[4]={24'h5678be,6'd0};
        data_i[4]={{32{32'hbad5eed5}},27'h66a3210,6'd0};
        iv={3{5'b10000}};
        #1;
        if ((ir & iv)!==iv) $fatal(1,"input blocked");
        tick;
        iv=0;
        if (ov!==0 || idle!==0) $fatal(1,"first hop");
        tick;
        repeat (5) begin
            if (ov!=={3{5'b00001}} || rd_o[0]!==rd_i[4] || ack_o[0]!==ack_i[4] ||
                    data_o[0]!==data_i[4] || idle!==0 || fault!==0) $fatal(1,"held transit");
            tick;
        end
        downstream='1;
        tick;
        if (idle!==1 || ov!==0) $fatal(1,"residual flit");
        for (integer i=0;i<128;i++) block_in[32*i+:32]=32'h6ac90000+i;
        writes=0; reads=0; beats=0; stalls=0;
        dma(0);
        dma(1);
        if (stalls==0) $fatal(1,"no local stalls");
        $display("PASS fabric planes=3 local_writes=%0d local_reads=%0d shared_beats=%0d",writes,reads,beats);
        $finish(0);
    end
endmodule
