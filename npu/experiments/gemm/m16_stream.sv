`timescale 1ns/1ps
// M16 N16 K16, 16 cores, II=1, ordered FP32 accumulation.
// Reserved Mesh mode. Memory ports address 128-byte logical beats.
// The domain enable also clocks the external memories and FMA pipelines.
// Each command covers one row-major, blocked A|B|C image, beta=0.
// RB and WB are transfer widths in 128 B beats, fixed at elaboration.
// RB=1/2 and WB=1/2/4. The compute array and the ISA do not change.
module m16_stream #(parameter integer RB=1, WB=1, LAT=16) (
 input wire clk, reset, fire, start, input wire [63:0] cmd,
 output logic busy, reject, output wire done, output logic bf,
 output wire [7:0] rd, output wire [17:0] ra[0:7], input wire [RB*1024-1:0] din[0:7],
 output wire issue, zero_acc, last_k, output wire [5:0] slot,
 output wire [4095:0] opa[0:15], opb[0:15],
 input wire [4095:0] result[0:15], output wire retire, output wire [5:0] retire_slot,
 output wire wr, output wire [17:0] wa[0:15], output wire [WB*1024-1:0] dout[0:15]
);
 // Axes encode 1,2,4 tiles. The pair 3,3 selects a 6x6 resident panel.
 wire large_panel=cmd[52:49]==4'hf;
 wire [31:0] m={20'd0,cmd[47:36]}, n={20'd0,cmd[31:20]}, k={20'd0,cmd[15:4]};
 wire [31:0] na=m*k, nb=k*n, nc=m*n;
 wire [31:0] gy=large_panel?24:4<<cmd[52:51], gx=large_panel?24:4<<cmd[50:49];
 wire [31:0] e=(gx*gy)>>2;
 wire geom=large_panel ? (m%24==0 && n%24==0 && k>=8) :
     (gy<=16 && gx<=16 && (m & (gy-1))==0 && (n & (gx-1))==0 && k*16>=e);
 // Both options accept exactly the same instruction domain. Do not relax
 // the minimum K when comparing silicon costs.
 // Each of eight slices has 4 MiB. A and B occupy opposite sides,
 // C splits evenly. C is striped across two independently writable subbanks.
 wire supported=(LAT==16 && (RB==1 || RB==2) && (WB==1 || WB==2 || WB==4))
                  || (LAT==4 && RB==2 && WB==4);
 wire legal=supported && cmd[63:53]==11'h6b0 && m!=0 && n!=0 && k!=0 &&
     cmd[35:32]==0 && cmd[19:16]==0 && cmd[3:0]==0 &&
     geom && 2*na+nc<=65536 && 2*nb+nc<=65536;
 logic [31:0] mt,nt,kt,ab,cb,ym,xm,beats;
 logic [1:0] shift,part;
 logic six;
 // A square grows by one row then one column. New inputs are consumed
 // progressively rather than waiting for the full panel to arrive.
 function automatic [5:0] coord(input [31:0] id,input [1:0] log_c,input logic square);
   integer r,d,i,j;
   begin
     if(square) begin
       r=id<1 ? 0 : id<4 ? 1 : id<9 ? 2 : id<16 ? 3 : id<25 ? 4 : 5;
       d=id-r*r;
       i=d<=r ? r : d-r-1; j=d<=r ? d : r;
     end else begin
       i=id>>log_c; j=id&((1<<log_c)-1);
     end
     coord={i[2:0],j[2:0]};
   end
 endfunction
 logic [31:0] ry,rx,rk,rphase,delay_left,ck,cphase,oy,ox,ophase;
 logic [2:0] rbank,bank,split_bank;
 // In a 6x6 wave, prefetch the last eight panels at 24-cycle intervals.
 // The last interval restores the wave period to exactly 36*Ktiles.
 // Minimum II between successive K panels at fixed physical width.
 wire [31:0] transfer=(ym>xm?ym:xm)/RB;
 wire [31:0] demand=transfer>(beats/4)?transfer:(beats/4);
 wire [31:0] stride=demand>LAT ? demand : LAT;
 wire [31:0] rperiod=!six ? stride : rk+1==kt ? 108 : rk+8>=kt ? 24 : 36;
 wire [31:0] beat_offset=rphase*RB;
 wire [31:0] period=!six ? stride : part==0 ? 36 : 18;
 wire [2:0] next_bank=bank==4 ? 0 : bank+1'b1;
 logic reading,computing,sending,parity,oparity;
 logic [31:0] remaining;
 wire en=fire && busy;
 assign rd={{4{en && reading && beat_offset<xm}},{4{en && reading && beat_offset<ym}}};
 assign issue=en && computing && cphase<(beats>>2);
 assign slot=cphase[5:0]+(part==2 ? 6'd18:6'd0);
 wire [5:0] src=coord(int'(slot),shift,ym==xm);
 wire [5:0] dst=coord(ophase/4,shift,ym==xm);
 assign zero_acc=ck==0;
 assign last_k=ck==kt-1;
 wire wave_end=ck==kt-1 && part!=1;
 // End-of-K tags follow precisely the same clock enables as the 16 FMAs.
 logic [7:0] pipe[0:LAT-2];
 always @(posedge clk) begin
   if(reset || !busy) begin
     for(integer h=0;h<LAT-1;h=h+1) pipe[h]<=0;
   end else if(fire) begin
     pipe[0]<={issue && last_k,parity,slot};
     for(integer h=1;h<LAT-1;h=h+1) pipe[h]<=pipe[h-1];
   end
 end
 wire [7:0] stamp=pipe[LAT-2];
 assign retire=en && stamp[7];
 assign retire_slot=stamp[5:0];
 // Release C immediately after slot 0. Each subsequent slot has 4/WB
 // beats of the preceding tile in which to finish its own narrow.
 wire start_send=retire && (retire_slot==0 || (six && retire_slot==18));
 logic pending,finish,pending2,finish2;
 assign wr=en && pending2;
 assign done=wr && finish2;
 always @(posedge clk) begin
   if(reset) begin
     busy<=0; reject<=0; pending<=0; pending2<=0; finish<=0; finish2<=0; bf<=0;
   end else if(fire) begin
     reject<=0;
     if(!busy) begin
       if(start) begin
         busy<=legal; reject<=!legal; bf<=cmd[48];
         mt<=m; nt<=n; kt<=k; ab<=na; cb<=na+nb;
         ym<=gy; xm<=gx; beats<=e; shift<=cmd[50:49]; six<=large_panel; part<=0;
         reading<=1; ry<=0; rx<=0; rk<=0; rphase<=0; rbank<=0;
         computing<=0; // With 2 beats/tick a square's first tile is ready at t=9.
         // Rectangular panels retain a conservative all-input barrier.
         delay_left<=RB==2 ? (gy==gx ? 9 : (gy>gx?gy:gx)/2+7) :
                     (gy==gx && gy>=16 ? 15 : (gy>gx ? gy:gx)+7); cphase<=0; ck<=0; bank<=0; parity<=0;
         remaining<=large_panel ? (m/24)*(n/24) :
             (m>>(2+int'(cmd[52:51])))*(n>>(2+int'(cmd[50:49])));
         sending<=0; ophase<=0; oy<=0; ox<=0; oparity<=0;
         pending<=0; finish<=0; pending2<=0; finish2<=0;
       end
     end else begin
       if(reading) begin
         if(rphase==rperiod-1) begin
           rphase<=0; rbank<=rbank==4 ? 0 : rbank+1'b1;
           if(rk==kt-1) begin
             rk<=0;
             if(rx+xm==nt) begin
               rx<=0; ry<=ry+ym; if(ry+ym==mt) reading<=0;
             end else rx<=rx+xm;
           end else rk<=rk+1;
         end else rphase<=rphase+1;
       end
       if(delay_left!=0) begin
         delay_left<=delay_left-1; if(delay_left==1) computing<=1;
       end
       if(computing) begin
         if(cphase==period-1) begin
           cphase<=0; bank<=next_bank;
           // In the last five panels, finish slots 0..17 then replay
           // those buffered panels for 18..35. Each ACC keeps K order.
           if(six && part==0 && ck+6==kt) begin
             part<=1; ck<=ck+1; split_bank<=next_bank;
           end else if(part==1 && ck==kt-1) begin
             part<=2; ck<=kt-5; bank<=split_bank;
           end else if(wave_end) begin
             part<=0;
             ck<=0; parity<=!parity; remaining<=remaining-1;
             if(remaining==1) computing<=0;
           end else ck<=ck+1;
         end else cphase<=cphase+1;
       end
       pending<=sending; pending2<=pending;
       finish<=sending && ophase==beats-WB && ox+xm==nt && oy+ym==mt;
       finish2<=finish;
       if(sending) begin
         if(six && ophase==72-WB) begin ophase<=72; sending<=0; end
         else if(ophase==beats-WB) begin
           ophase<=0; sending<=0; oparity<=!oparity;
           if(ox+xm==nt) begin ox<=0; oy<=oy+ym; end else ox<=ox+xm;
         end else ophase<=ophase+WB;
       end
       if(start_send) sending<=1;
       if(done) busy<=0;
     end
   end
 end
 // East A, west B to (x,x), then a N/S fork. Equal-distance N/S taps
 // are copies of the same stream. One register per hop, no free advance.
 logic [RB*1024-1:0] hop[0:7][1:7];
 logic [9:0] tag[1:7]; // B valid, A valid, bank, tile, beat
 always @(posedge clk) begin
   if(reset || !busy) begin
     for(integer h=1;h<=7;h=h+1) tag[h]<=0;
   end else if(fire) begin
     tag[1]<={rd[4],rd[0],rbank,beat_offset[4:0]};
     for(integer h=2;h<=7;h=h+1) tag[h]<=tag[h-1];
     for(integer i=0;i<8;i=i+1) begin
       hop[i][1]<=din[i];
       for(integer h=2;h<=7;h=h+1) hop[i][h]<=hop[i][h-1];
     end
   end
 end
 for(genvar i=0;i<4;i=i+1) begin: input_ports
   assign ra[i]=18'(((ry+(beat_offset/4)*4+i)*kt+rk)*4+beat_offset%4);
   assign ra[i+4]=18'((ab+rk*nt+rx+(beat_offset/4)*4+i)*4+beat_offset%4);
 end
 for(genvar z=0;z<16;z=z+1) begin: core
   localparam integer Y=z/4, X=z%4, DA=X+1, DB=4-X+((Y>X)?(Y-X):(X-Y));
   logic [1023:0] a[0:119],b[0:119];
   logic [4095:0] outq[0:71];
   wire [9:0] ta=tag[DA],tb=tag[DB];
   always @(posedge clk) if(en) begin
     for(integer h=0;h<RB;h=h+1) begin
       if(ta[8]) a[int'(ta[7:5])*24+int'(ta[4:0])+h]<=hop[Y][DA][h*1024+:1024];
       if(tb[9]) b[int'(tb[7:5])*24+int'(tb[4:0])+h]<=hop[4+X][DB][h*1024+:1024];
     end
     if(retire) outq[int'(stamp[6])*36+int'(retire_slot)]<=result[z];
   end
   for(genvar h=0;h<4;h=h+1) begin: gather
     assign opa[z][h*1024+:1024]=a[int'(bank)*24+int'(src[5:3])*4+h];
     assign opb[z][h*1024+:1024]=b[int'(bank)*24+int'(src[2:0])*4+h];
   end
   // Private return lane from each inner core to the outer core, then
   // a pair of lanes to the adjacent slice. Balance the near path by 1.
   wire [31:0] addr=cb+(oy+int'(dst[5:3])*4+Y)*nt+ox+int'(dst[2:0])*4+X;
   logic [WB*1024-1:0] first_hop,wrdata;
   logic [17:0] first_addr,wraddr;
   always @(posedge clk) if(en) begin
     if(sending) begin
       first_hop<=outq[int'(oparity)*36+ophase/4][ophase[1:0]*1024+:WB*1024];
       first_addr<=18'(addr*4+ophase%4);
     end
     if(pending) begin wrdata<=first_hop; wraddr<=first_addr; end
   end
   assign wa[z]=wraddr;
   assign dout[z]=wrdata;
 end
endmodule
