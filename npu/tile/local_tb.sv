`timescale 1ns/1ps
module local_tb;
    localparam integer BLOCKS = 5;  // probe non-power-of-two depth and alias rejection
    localparam integer BEATS = BLOCKS*16;
    reg clk, rst_n;
    reg [2:0] valid, store;
    reg [2:0][17:0] addr;
    reg [2:0][255:0] wdata;
    wire [2:0] ready;
    wire [2:0][255:0] rdata;
    wire conflict, fault;
    npu_local #(.BLOCKS(BLOCKS)) dut(.*);

    reg [255:0] image [0:BEATS-1];
    integer turn [0:15], waited [0:2];
    reg [2:0] returning, accepted;
    reg [255:0] snapshot [0:2];
    integer cycles, reads, writes, collisions, parallel_grants, mixed, errors;
    reg [31:0] seed;

    // Independent model. Pick the first requester encountered while walking
    // around the three clients, record read snapshots at grant, observe
    // the public handshake and data *before* the next rising edge.
    task automatic tick;
        reg [2:0] fire, bad;
        reg clash;
        integer target [0:2];
        integer count, winner, client;
        begin
            #2;
            fire=0; bad=0; clash=0;
            if (!rst_n) begin
                returning=0;
                for (integer b=0; b<16; b=b+1) turn[b]=0;
                for (integer j=0; j<3; j=j+1) waited[j]=0;
            end else begin
                for (integer j=0; j<3; j=j+1) begin
                    target[j]=int'(addr[j]);
                    bad[j]=valid[j] && target[j]>=BEATS;
                    if (returning[j]) begin
                        if (!valid[j] || store[j] || rdata[j]!==snapshot[j])
                            $fatal(1,"read mismatch c=%0d p=%0d got=%h want=%h",
                                   cycles,j,rdata[j],snapshot[j]);
                        reads=reads+1;
                    end
                end
                for (integer b=0; b<16; b=b+1) begin
                    count=0; winner=-1;
                    for (integer k=0; k<3; k=k+1) begin
                        client=(turn[b]+k)%3;
                        if (valid[client] && !returning[client] && !bad[client] &&
                            (target[client]%16)==b) begin
                            if (count==0) winner=client;
                            count=count+1;
                        end
                    end
                    if (count>1) clash=1;
                    if (winner>=0) begin
                        turn[b]=(winner+1)%3;
                        fire[winner]=1;
                        if (store[winner]) begin
                            image[target[winner]]=wdata[winner];
                            writes=writes+1;
                        end else snapshot[winner]=image[target[winner]];
                    end
                end
            end
            accepted=returning | (fire & store);
            if (ready!==accepted || conflict!==clash || fault!==( |bad))
                $fatal(1,"control c=%0d addr=%h valid=%b store=%b ready=%b expected=%b conflict=%b/%b fault=%b/%b",
                       cycles,addr,valid,store,ready,accepted,conflict,clash,fault,|bad);
            if (clash) collisions=collisions+1;
            if (&fire) parallel_grants=parallel_grants+1;
            if ((|returning) && (|fire)) mixed=mixed+1;
            if (|bad) errors=errors+1;
            for (integer j=0; j<3; j=j+1) begin
                if (!rst_n || !valid[j] || accepted[j] || bad[j]) waited[j]=0;
                else waited[j]=waited[j]+1;
                if (waited[j]>3) $fatal(1,"starvation c=%0d p=%0d",cycles,j);
            end
            returning=fire & ~store;
            #2 clk=1;
            #3 clk=0;
            #1 cycles=cycles+1;
        end
    endtask

    initial begin
        clk=0; rst_n=0; valid=0; store=0; addr=0; wdata=0;
        cycles=0; reads=0; writes=0; collisions=0; parallel_grants=0; mixed=0; errors=0;
        seed=32'h392d_7ec1;
        tick();
        rst_n=1;
        valid=1; store=1;
        for (integer k=0; k<BEATS; k=k+1) begin
            addr[0]=18'(k);
            wdata[0]={8{32'h1357_0000+k}};
            tick();
        end

        // All three grant in parallel. A same-bank writer may issue while
        // another client takes its previous read response.
        valid=7; store=7; addr={18'd50,18'd33,18'd16};
        wdata={256'h1234,256'h5678,256'h9abc}; tick();
        store=0; tick(); tick();
        valid=1; addr[0]=16; tick();
        valid=3; addr[1]=16; store=2; tick();
        valid=1; tick(); tick();

        // Same bank, different rows. Next let the round-robin clients all read.
        valid=7; store=7; addr={18'd35,18'd19,18'd3};
        repeat (12) tick();
        store=0;
        repeat (12) tick();
        while (valid!=0) begin valid=valid & ~accepted; tick(); end

        // One invalid block cannot alias a legal location or suppress an
        // independent valid request. A reset abandons an in-flight response.
        valid=7; store=7; addr={18'h3ffff,18'd80,18'd0}; tick();
        valid=1; store=0; tick();
        rst_n=0; tick();
        rst_n=1; tick(); tick();

        // Deterministic mixed traffic. A blocked client never changes its pins.
        for (integer i=0; i<3000; i=i+1) begin
            for (integer p=0; p<3; p=p+1) begin
                if (!valid[p] || accepted[p]) begin
                    seed=seed*32'd1664525+32'd1013904223;
                    valid[p]=|seed[18:17];
                    store[p]=seed[15];
                    addr[p]=18'(seed%BEATS);
                    if ((i%8)<4) addr[p]=18'((seed%BLOCKS)*16+7);
                    wdata[p]={seed,~seed,seed+32'd1,seed+32'd2,seed+32'd3,seed+32'd4,seed+32'd5,seed+32'd6};
                end
            end
            tick();
        end
        while (valid!=0) begin valid=valid & ~accepted; tick(); end
        // Check every stored bit after all stores have drained.
        valid=1; store=0;
        for (integer k=0; k<BEATS; k=k+1) begin
            addr[0]=18'(k); tick(); tick();
        end
        valid=0; tick();
        if (errors!=1 || collisions<100 || parallel_grants<10 || mixed<100 ||
            reads<500 || writes<500) $fatal(1,"insufficient coverage");
        $display("LOCAL_PASS cycles=%0d reads=%0d writes=%0d conflicts=%0d parallel=%0d mixed=%0d faults=%0d",
                 cycles,reads,writes,collisions,parallel_grants,mixed,errors);
        $finish;
    end
endmodule
