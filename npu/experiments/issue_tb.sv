// Drive the full issue cut at its arithmetic boundaries. Every lane has
// a distinct value so a truncated row or a permuted column is observable.
module issue_tb;
    localparam integer LAT=121;
    localparam [63:0] FILL=64'h3b000000_00000000, ZERO7=64'h20070000_00000000,
        ZERO4=64'h20040000_00000000, MMA7=64'h21070000_00000000,
        TO_ACC2=64'h23020000_00000000, FROM_ACC7=64'h220f0700_00000000,
        READ15=64'h20000f00_00000000, EXIT=64'hff000000_00000000;
    reg clk=0, rst_n=0, enable=1, cancel=0, panel=0, step=1, inject=0, vector_valid=0;
    reg [63:0] imem_word=FILL;
    reg [8191:0] vector_data, result, newest;
    wire [8191:0] matrix_ps, matrix_a, matrix_b;
    wire [15:0] pc;
    wire issue, fault, retired, halted, matrix_valid;
    issue_path dut(.clk,.rst_n,.enable,.cancel,.words(17'd9),.shared_blocks(17'd1),
        .imem_word,.dma_done(4'd0),.mem_ready(1'b0),.mem_rdata(256'd0),
        .panel,.step,.inject,.clear_sum(1'b0),.ring_read(panel),.ring_write(panel),
        .ring_addr(4'd15),.panel_a(4096'd0),.panel_b(4096'd0),.partial_in(8192'd0),
        .result,.vector_data,.vector_dst(4'd0),.vector_ready(1'b1),.vector_valid,
        .vector_illegal(1'b0),.bf16(1'b0),.issue,.fault,.pc,.retired,.halted,
        .matrix_valid,.matrix_ps,.matrix_a,.matrix_b);

    task tick;
        begin #1 clk=1; #1 clk=0; end
    endtask
    task check(input [15:0] index,input [63:0] word,input fire,wb);
        begin
            imem_word=word;
            #1;
            if ({pc,fault,issue,retired}!=={index,1'b0,fire,wb})
                $fatal(1,"PC %d expected %d fault=%b issue=%b wb=%b",pc,index,fault,issue,retired);
            tick;
        end
    endtask
    initial begin
        for (integer i=0; i<256; i=i+1) vector_data[32*i+:32]=32'h40000000+i;
        result=0;
        newest=~vector_data;
        tick;
        rst_n=1;
        check(0,FILL,1,0);
        vector_valid=1;
        check(1,ZERO7,0,0);
        vector_valid=0;
        cancel=1;
        check(1,ZERO7,0,0);
        cancel=0;
        check(1,ZERO7,1,0);
        check(2,ZERO7,1,0);
        check(3,ZERO4,1,0);
        repeat (LAT-3) check(4,MMA7,0,0);
        check(4,MMA7,0,1); // First ACC7 is stale.
        result=newest;
        #1;
        if (matrix_valid!==1 || matrix_ps!==newest) $fatal(1,"missing newest ACC7 bypass");
        check(4,MMA7,1,1);
        check(5,TO_ACC2,0,1); // Unrelated ACC4 retirement owns the write port.
        check(5,TO_ACC2,1,0);
        repeat (LAT-3) check(6,FROM_ACC7,0,0);
        result=vector_data ^ {256{32'h12345678}};
        check(6,FROM_ACC7,1,1);
        imem_word=READ15;
        #1;
        if (matrix_a!==result || matrix_b!==vector_data) $fatal(1,"ACC2V forwarding");
        check(7,READ15,1,0);
        repeat (LAT-1) check(8,EXIT,0,0);
        check(8,EXIT,1,1);
        if (halted!==1) $fatal(1,"EXIT drain");

        // Freeze before the first return. On a ring wrap the next
        // operation samples the old tile while the write replaces it.
        enable=0;
        panel=1;
        inject=1;
        repeat (2) tick;
        inject=0;
        repeat (LAT-2) tick;
        step=0;
        result=newest;
        #1;
        if (retired!==0) $fatal(1,"retirement during freeze");
        tick;
        step=1;
        tick;
        result=vector_data;
        inject=1;
        #1;
        if (retired!==1 || matrix_ps!==newest) $fatal(1,"ring read before write");
        tick;
        if (matrix_ps!==vector_data) $fatal(1,"ring write");
        $display("PASS full issue lanes=256");
    end
endmodule
