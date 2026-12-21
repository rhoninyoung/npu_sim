`timescale 1ns/1ps
// One core, II=1. LAT=16 uses one FP32 FMA per lane per stage.
// LAT=4 chains four rounded FMAs per stage to challenge the critical path.
// Consumers must be >=LAT enabled edges apart. No arithmetic reassociation.
module m16_k16_pipe #(parameter integer LAT=16)(
 input wire clk,clear,fire,bf,issue,zero_acc,last_k,
 input wire [5:0] slot, input wire [4095:0] a,b,
 output wire [4095:0] result, output wire valid, output wire [5:0] sid
);
 import mesh16_fp::*;
 function automatic [8191:0] outer(input logic mode,input logic [4095:0] x,y,
                                    input logic [8191:0] ps,input integer s);
   for(integer i=0;i<16;i=i+1)
     for(integer j=0;j<16;j=j+1)
       outer[(16*i+j)*32+:32]=fma16(mode,x[(16*i+s)*16+:16],
             y[(16*s+j)*16+:16],ps[(16*i+j)*32+:32]);
 endfunction
 function automatic [8191:0] advance(input logic mode,input logic [4095:0] x,y,
                                      input logic [8191:0] ps,input integer s);
   logic [8191:0] tmp;
   tmp=ps;
   for(integer k=0;k<16/LAT;k=k+1)
     tmp=outer(mode,x,y,tmp,s*(16/LAT)+k);
   advance=tmp;
 endfunction
 function automatic [4095:0] pack16(input logic mode,input logic [8191:0] ps);
   for(integer i=0;i<256;i=i+1) pack16[i*16+:16]=narrow(mode,ps[i*32+:32]);
 endfunction
 logic [8191:0] acc[0:35],partial[0:LAT-2];
 logic [4095:0] ap[0:LAT-2],bp[0:LAT-2];
 logic [7:0] tags[0:LAT-2];
 wire [7:0] tail=tags[LAT-2];
 wire [8191:0] update=tail[7] ? advance(bf,ap[LAT-2],bp[LAT-2],partial[LAT-2],LAT-1) : 0;
 assign valid=fire && tail[7] && tail[6];
 assign sid=tail[5:0];
 assign result=valid ? pack16(bf,update) : 0;
 always @(posedge clk) begin
   if(clear) begin
     for(integer s=0;s<LAT-1;s=s+1) tags[s]<=0;
   end else if(fire) begin
     tags[0]<={issue,last_k,slot};
     if(issue) begin
       ap[0]<=a; bp[0]<=b;
       partial[0]<=advance(bf,a,b,zero_acc ? 8192'b0:acc[slot],0);
     end
     for(integer s=1;s<LAT-1;s=s+1) begin
       tags[s]<=tags[s-1];
       if(tags[s-1][7]) begin
         ap[s]<=ap[s-1]; bp[s]<=bp[s-1];
         partial[s]<=advance(bf,ap[s-1],bp[s-1],partial[s-1],s);
       end
     end
     if(tail[7] && !tail[6]) acc[sid]<=update;
   end
 end
endmodule

// ACTIVE is a verification knob. A partial run checks the indicated cores'
// data and all addresses. The design configuration is always 16 cores.
module m16_gemm #(parameter integer ACTIVE=16,RB=1,WB=1,LAT=16)(
 input wire clk,reset,fire,start,input wire [63:0] cmd,
 output wire busy,reject,done,output wire [7:0] rd,output wire [17:0] ra[0:7],
 input wire [RB*1024-1:0] din[0:7],output wire wr,output wire [17:0] wa[0:15],
 output wire [WB*1024-1:0] dout[0:15],output wire issue,output wire tag_fault
);
 wire bf,zero_acc,last_k,retire;
 wire [5:0] slot,retire_slot;
 wire [4095:0] opa[0:15],opb[0:15],result[0:15];
 wire [15:0] mismatch;
 m16_stream #(.RB(RB),.WB(WB),.LAT(LAT)) ctrl(.*);
 for(genvar z=0;z<16;z=z+1) begin: cores
   if(z<ACTIVE) begin: active
     wire valid;
     wire [5:0] sid;
     m16_k16_pipe #(.LAT(LAT)) pipe(.clear(reset || !busy),.a(opa[z]),.b(opb[z]),.result(result[z]),.*);
     assign mismatch[z]=busy && ((retire!=valid) || (valid && sid!=retire_slot));
   end else begin: inactive
     assign mismatch[z]=0;
     assign result[z]=0;
   end
 end
 assign tag_fault=|mismatch;
endmodule
