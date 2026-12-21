`timescale 1ns/1ps
// D7: D6 shape fields, distributed C. A/B physical slice offsets start at
// zero. The first read is a constant address accepted WITH the command.
// Eight 128 B synchronous read ports. One register per traversed Mesh link.
// C uses a reserved wide write to sixteen 32 B single-port banks per core.
module lean #(localparam integer ROWS=256)(
 input wire clk,reset,fire,start,input wire [63:0] cmd,
 output logic busy,reject, output wire done,
 output wire [7:0] rd, output wire [14:0] ra[0:7], input wire [1023:0] din[0:7],
 output wire issue, write_en, output wire [15:0] dest, output wire fault,
 input wire [15:0] probe, input wire [9:0] select_row[0:15],
 output wire [1023:0] observed[0:15],output wire [4:0] fifo_addr
);
 wire [31:0] m={20'd0,cmd[47:36]}, n={20'd0,cmd[31:20]}, k={20'd0,cmd[15:4]};
 wire big=cmd[52:49]==15;
 wire [31:0] r=big?6:1<<cmd[52:51],c=big?6:1<<cmd[50:49];
 wire legal=cmd[63:53]==11'h6b8 && m!=0 && n!=0 && k!=0 && cmd[35:32]==0 && cmd[19:16]==0 && cmd[3:0]==0 &&
      (big ? (m%24==0 && n%24==0) : (r<=4 && c<=4 && (m&(4*r-1))==0 && (n&(4*c-1))==0)) &&
      m*k<=32768 && n*k<=32768 && m*n<=16*ROWS && m*k+n*k+m*n<=65536;
 wire accept=!reset && fire && !busy && start && legal;
 wire en=fire && busy;
 logic bf,six;
 logic [31:0] mt,nt,kt,rr,cc,count,fill;
 logic [31:0] ry,rx,rk,rs,cy,cx,ck,cs;
 logic reading,computing;
 logic [2:0] ra0,rb0,ca0,cb0;
 wire [31:0] period=six?36:16;
 wire [31:0] slots=rr*cc;
 `include "order.svh"
 function automatic [2:0] wrap6(input [2:0] offset,input [31:0] add);
   integer v;
   begin
     v=int'(offset)+add;
     wrap6=3'(v>=6 ? v-6 : v);
   end
 endfunction
 wire [5:0] row_major={3'(cc==1?cs:cc==2?cs/2:cs/4),3'(cs&(cc-1))};
 wire [5:0] col_major={3'(cs&(rr-1)),3'(rr==1?cs:cs/2)};
 wire [5:0] ij=(rr==cc && rr>=4)?ordered(six,cs[5:0]):cc>=rr?col_major:row_major;
 wire [2:0] ai=wrap6(ca0,int'(ij[5:3])),bi=wrap6(cb0,int'(ij[2:0]));
 wire [31:0] idx=(cy+int'(ij[5:3]))*nt+cx+int'(ij[2:0]);
 assign issue=en && computing && cs<slots;
 wire ending=ck==kt-1;
 wire last=ending && cs==slots-1 && cy+rr==mt && cx+cc==nt;
 logic [17:0] wt[0:15];
 assign write_en=en && wt[15][17];
 assign done=write_en && wt[15][16];
 assign dest=wt[15][15:0];
 always @(posedge clk) begin
   if(reset || !busy) begin
     for(integer s=0;s<16;s=s+1) wt[s]<=0;
   end else if(fire) begin
     wt[0]<={issue && ending,last,idx[15:0]};
     for(integer s=1;s<16;s=s+1) wt[s]<=wt[s-1];
   end
 end
 always @(posedge clk) begin
   if(reset) begin busy<=0;reject<=0; end
   else if(fire) begin
     reject<=0;
     if(!busy && start) begin
       reject<=!legal; busy<=legal; bf<=cmd[48]; six<=big;
       mt<=m/4; nt<=n/4; kt<=k; rr<=r; cc<=c;
       reading<=1; ry<=0;rx<=0;rk<=0;rs<=1;ra0<=0;rb0<=0;
       computing<=0;cy<=0;cx<=0;ck<=0;cs<=0;ca0<=0;cb0<=0;count<=1;
       fill<=r==c ? (r==1?10:12) : (r>c?r:c)*4+6;
     end else if(busy) begin
       if(reading) begin
         if(rs==period-1) begin
           rs<=0;ra0<=wrap6(ra0,rr);rb0<=wrap6(rb0,cc);
           if(rk==kt-1) begin
             rk<=0;
             if(rx+cc==nt) begin
               rx<=0;ry<=ry+rr; if(ry+rr==mt) reading<=0;
             end else rx<=rx+cc;
           end else rk<=rk+1;
         end else rs<=rs+1;
       end
       if(count<fill) begin
         count<=count+1; if(count+1==fill) computing<=1;
       end
       if(computing) begin
         if(cs==period-1) begin
           cs<=0;ca0<=wrap6(ca0,rr);cb0<=wrap6(cb0,cc);
           if(ending) begin
             ck<=0;
             if(cx+cc==nt) begin
               cx<=0;cy<=cy+rr; if(cy+rr==mt) computing<=0;
             end else cx<=cx+cc;
           end else ck<=ck+1;
         end else cs<=cs+1;
       end
       if(done) busy<=0;
     end
   end
 end

 // Left endpoints carry A rows. Permute right rows 0,1,2 so the longest
 // B route is 6 instead of 7 hops. Ports carry slice-local beat indices.
 assign rd=accept?8'hff:{{4{en && reading && rs<cc*4}},{4{en && reading && rs<rr*4}}};
 for(genvar h=0;h<4;h=h+1) begin:addr
   assign ra[h]=!busy ? 0:15'(((ry+rs/4)*kt+rk)*4+rs%4);
   assign ra[4+h]=!busy ? 0:15'((rk*nt+rx+rs/4)*4+rs%4);
 end
 // din is the registered response to the previous cycle's request.
 logic [9:0] tags[0:5];
 wire [1023:0] link[0:7][0:5];
 logic [1023:0] hop[0:7][1:5];
 for(genvar p=0;p<8;p=p+1) begin:route
   assign link[p][0]=din[p];
   for(genvar h=1;h<6;h=h+1) begin:delayline
     always @(posedge clk) if(en && tags[h-1][p<4?8:9]) hop[p][h]<=link[p][h-1];
     assign link[p][h]=hop[p][h];
   end
 end
 always @(posedge clk) begin
   if(reset || !busy) begin
     tags[0]<=accept ? 10'h300 : 0;
     for(integer h=1;h<6;h=h+1) tags[h]<=0;
   end else if(fire) begin
     tags[0]<={rd[4],rd[0],wrap6(ra0,rs/4),wrap6(rb0,rs/4),rs[1:0]};
     for(integer h=1;h<6;h=h+1) tags[h]<=tags[h-1];
   end
 end
 wire [15:0] errors;
 for(genvar z=0;z<16;z=z+1) begin:core
   localparam integer Y=z/4,X=z%4,BY=X==0 ? 1 : X==1 ? 2 : X==2 ? 0 : 3;
   localparam integer DA=X+1,DB=4-X+((Y>BY)?(Y-BY):(BY-Y));
   wire [9:0] ta=tags[DA-1],tb=tags[DB-1];
   // Six circular slots per operand, four independent 128B lanes. Storage maps to small
   // distributed registers. No full-tile read from the single-port SPM.
   logic [1023:0] a[0:23],b[0:23];
   always @(posedge clk) if(en) begin
     if(ta[8]) a[{ta[7:5],ta[1:0]}]<=link[Y][DA-1];
     if(tb[9]) b[tb[4:0]]<=link[4+BY][DB-1];
   end
   wire [4095:0] opa,opb,result;
   for(genvar h=0;h<4;h=h+1) begin:gather
     assign opa[1024*h+:1024]=a[int'(ai)*4+h];
     assign opb[1024*h+:1024]=b[int'(bi)*4+h];
   end
   wire valid,bad;
   lean_pipe pipe(.clk(clk),.clear(reset||!busy),.fire(fire),.bf(bf),.issue(issue),
     .zero_acc(ck==0),.last_k(ending),.six(six),.a(opa),.b(opb),.valid(valid),.result(result),.fault(bad));
   assign errors[z]=bad || (valid!=write_en) ||
       (issue && ((ta[8] && ai==ta[7:5]) || (tb[9] && bi==tb[4:2])));
   if(z==0) assign fifo_addr=pipe.ptr;
   // An exclusive, 256-row local window. All 16 banks write one row
   // together. Read four banks synchronously in any non-store cycle.
   wire [255:0] response[0:15];
   logic [1:0] part_q;
   always @(posedge clk) if(!write_en && probe[z]) part_q<=select_row[z][1:0];
   for(genvar g=0;g<4;g=g+1) begin: read_port
     assign observed[z][g*256+:256]=response[4*int'(part_q)+g];
   end
   for(genvar h=0;h<16;h=h+1) begin:local_bank
     logic [255:0] ram[0:ROWS-1];
     logic [255:0] q;
     always @(posedge clk) begin
       if(write_en) ram[dest[7:0]]<=result[256*h+:256];
       else if(probe[z] && select_row[z][1:0]==2'(h/4)) q<=ram[select_row[z][9:2]];
     end
     assign response[h]=q;
   end
 end
 assign fault=busy && (|errors || (write_en && (int'(dest)>=ROWS || |probe)));
endmodule
