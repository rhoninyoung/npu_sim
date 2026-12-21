`timescale 1ns/1ps
// Fixed 16-stage ordered K16. The recirculation delay is exactly 16 or
// 36 edges. Only the latter uses a 20-entry, parity-banked synchronous FIFO.
// No general random-access ACC or variable-latency instructions on this path.
module lean_pipe(
 input wire clk,clear,fire,bf,issue,zero_acc,last_k,six,
 input wire [4095:0] a,b, output wire [4095:0] result,
 output wire valid, fault
);
 import mesh16_fp::*;
 function automatic [8191:0] outer(input logic mode,input logic [4095:0] x,y,
                                    input logic [8191:0] ps,input integer s);
   for(integer i=0;i<16;i=i+1)
     for(integer j=0;j<16;j=j+1)
       outer[(16*i+j)*32+:32]=fma16(mode,x[(16*i+s)*16+:16],
             y[(16*s+j)*16+:16],ps[(16*i+j)*32+:32]);
 endfunction
 function automatic [4095:0] pack16(input logic mode,input logic [8191:0] ps);
   for(integer i=0;i<256;i=i+1) pack16[i*16+:16]=narrow(mode,ps[i*32+:32]);
 endfunction
 logic [8191:0] partial[0:15];
 logic [4095:0] ap[0:14],bp[0:14];
 logic [1:0] tag[0:15];
 logic [19:0] avail;
 logic [4:0] ptr;
 logic [8191:0] even[0:9],odd[0:9],rd_even,rd_odd;
 wire [4:0] next=ptr==19 ? 0 : ptr+1'b1;
 wire [8191:0] feedback=six ? (ptr[0]?rd_odd:rd_even) : partial[15];
 wire save=tag[15][1] && !tag[15][0];
 assign fault=fire && !clear && issue && !zero_acc && !(six ? avail[ptr]:save);
 assign valid=fire && !clear && &tag[15];
 assign result=valid ? pack16(bf,partial[15]) : 0;
 always @(posedge clk) begin
   if(clear) begin
     avail<=0; ptr<=0;
     for(integer s=0;s<16;s=s+1) tag[s]<=0;
   end else if(fire) begin
     if(six) begin
       // Write t, pre-read t+19, consume t+20. Each bank is 1RW.
       if(ptr[0]) begin
         if(save) odd[ptr[4:1]]<=partial[15];
         if(avail[next]) rd_even<=even[next[4:1]];
       end else begin
         if(save) even[ptr[4:1]]<=partial[15];
         if(avail[next]) rd_odd<=odd[next[4:1]];
       end
       avail[ptr]<=save;
       ptr<=next;
     end
     tag[0]<={issue,last_k};
     if(issue) begin
       ap[0]<=a; bp[0]<=b;
       partial[0]<=outer(bf,a,b,zero_acc ? 8192'b0:feedback,0);
     end
     for(integer s=1;s<16;s=s+1) begin
       tag[s]<=tag[s-1];
       if(tag[s-1][1]) begin
         if(s<15) begin ap[s]<=ap[s-1]; bp[s]<=bp[s-1]; end
         partial[s]<=outer(bf,ap[s-1],bp[s-1],partial[s-1],s);
       end
     end
   end
 end
endmodule
