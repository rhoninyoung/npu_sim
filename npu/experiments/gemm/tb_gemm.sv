`timescale 1ns/1ps
// Independent four-state simulation. No C++ code is linked.
module tb_gemm #(parameter integer ACTIVE=16);
 logic clk=0,reset=1,fire=1,start=0;
 logic [63:0] cmd;
 wire busy,reject,done,issue,wr,tag_fault;
 wire [7:0] rd;
 wire [17:0] ra[0:7],wa[0:15];
 wire [1023:0] din[0:7],dout[0:15];
 logic [1023:0] mem[0:262143];
 bit seen[0:262143];
 integer beats,base,cycles=0,work=0,reads=0,writes=0,stalls=0,period;
 string iname,oname;
 npu_gemm #(.ACTIVE(ACTIVE)) dut(.*);
 for(genvar i=0;i<8;i=i+1) assign din[i]=mem[ra[i]];
 always #5 clk=~clk;
 initial begin
   if(!$value$plusargs("cmd=%h",cmd) || !$value$plusargs("beats=%d",beats) ||
      !$value$plusargs("input=%s",iname) || !$value$plusargs("output=%s",oname) ||
      !$value$plusargs("period=%d",period)) $fatal(1,"missing args");
   base=((int'(cmd[47:32])+int'(cmd[31:16]))*int'(cmd[15:0]))/64;
   $readmemh(iname,mem,0,beats-1);
   @(negedge clk); reset=0; start=1;
   @(negedge clk); start=0;
   forever begin
     fire=(period==0 || (cycles+1)%period!=0);
     @(negedge clk);
   end
 end
 always @(posedge clk) if(!reset) begin
   cycles=cycles+1;
   if(reject || tag_fault!==0 || cycles>50000) $fatal(1,"bad command, pipeline tag or timeout");
   if(!fire) stalls=stalls+1;
   if(issue) work=work+1;
   for(integer i=0;i<8;i=i+1) if(rd[i]) begin
     if(int'(ra[i])>=base) $fatal(1,"illegal read");
     reads=reads+1;
   end
   if(wr) begin
     writes=writes+16;
     for(integer i=0;i<16;i=i+1) begin
       if(int'(wa[i])<base || int'(wa[i])>=beats || seen[wa[i]] || ^dout[i]===1'bx)
         $fatal(1,"bad write core=%0d cycle=%0d",i,cycles);
       seen[wa[i]]=1;
       mem[wa[i]]=dout[i];
     end
   end
   if(done) begin
     if(writes!=beats-base) $fatal(1,"write coverage");
     $writememh(oname,mem,0,beats-1);
     $display("cycles=%0d work=%0d read_beats=%0d write_beats=%0d stalls=%0d",cycles,work,reads,writes,stalls);
     $finish;
   end
 end
endmodule
