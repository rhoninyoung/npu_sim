`timescale 1ns/1ps
// One isolated flit at a time. Every input FIFO, including local injection,
// costs one edge. A bubble or a detour would change the observed latency.
module routes_tb;
    bit clk,rst_n;
    bit [35:0] inject;
    wire [35:0] ready,eject;
    reg [29:0] data_i[0:35];
    wire [29:0] data_o[0:35];
    wire idle;
    npu_df #(.W(30)) dut(.clk,.rst_n,.inject,.ready,.data_i,.eject,.accept('1),.data_o,.idle);
    task tick;
        begin #1 clk=1; #1 clk=0; #1; end
    endtask
    function integer distance(input integer a,b);
        distance=a>b ? a-b : b-a;
    endfunction

    integer hops,paths;
    initial begin
        paths=0;
        tick;
        rst_n=1;
        for (integer src=0;src<36;src++) for (integer dst=0;dst<36;dst++) begin
            hops=distance(src%6,dst%6)+distance(src/6,dst/6);
            data_i[src]={18'h2b3c5,src[5:0],dst[5:0]};
            inject=36'd1<<src;
            #1;
            if (idle!==1 || ready[src]!==1 || eject!==0) $fatal(1,"injection");
            tick;
            inject=0;
            repeat(hops) begin
                if (idle!==0 || eject!==0) $fatal(1,"premature exit %d -> %d",src,dst);
                tick;
            end
            if (eject!==(36'd1<<dst) || data_o[dst]!==data_i[src]) $fatal(1,"path %d -> %d",src,dst);
            tick;
            if (idle!==1 || eject!==0) $fatal(1,"residual traffic");
            paths++;
        end
        $display("PASS routes=%0d",paths);
        $finish(0);
    end
endmodule
