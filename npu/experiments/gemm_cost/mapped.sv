`timescale 1ns/1ps
// An explicit Shared layout contract, distinct from a private Core-SPM store.
// A/B occupy 30 MiB (3.75 MiB/slice). The last 256 KiB of each slice
// comprise two physically distributed 128 KiB 1RW subbanks. Read-only
// consumers can address them via two existing XY planes after publication.
// Request address (128 B units): slice[17:15], 1111[14:11], bank[10], row+part[9:0].
module mapped(
 input wire clk,reset,fire,start,input wire [63:0] cmd,
 output wire busy,reject,done,output wire [7:0] rd,output wire [14:0] ra[0:7],
 input wire [1023:0] din[0:7],output wire issue,write_en,output wire [15:0] dest,
 output wire fault,output wire [4:0] fifo_addr,
 input wire [15:0] request, output wire [15:0] grant, input wire [17:0] address[0:15],
 output wire [15:0] response, input wire [15:0] take, output wire [1055:0] payload[0:15],
 output wire idle
);
 wire [15:0] probe;
 wire [9:0] select_row[0:15];
 wire [1023:0] observed[0:15];
 wire [35:0] qi,qr,qe,qa,di,dr,de,da;
 wire [29:0] qin[0:35],qout[0:35];
 wire [1056:0] dinet[0:35],dout[0:35];
 wire qidle,didle;
 wire [15:0] held;
 logic published;
 logic [8:0] extent;
 wire [31:0] m={20'd0,cmd[47:36]},n={20'd0,cmd[31:20]},k={20'd0,cmd[15:4]};
 wire fits=m*k<=30720 && n*k<=30720;
 wire start_ok=start && idle;
 wire [63:0] checked=fits?cmd:0;
 lean dut(.cmd(checked),.start(start_ok),.*);
 assign idle=qidle && didle && !(|held);
 always @(posedge clk) begin
   if(reset) begin published<=0; extent<=0; end
   else begin
     if(!busy && fire && start_ok) begin
       published<=0; extent<=9'((m*n)/16);
     end
     if(done) published<=1;
   end
 end
 m16_df #(.W(30)) requests(.clk(clk),.rst_n(!reset),.inject(qi),.ready(qr),.data_i(qin),
             .eject(qe),.accept(qa),.data_o(qout),.idle(qidle));
 m16_df #(.W(1057)) data(.clk(clk),.rst_n(!reset),.inject(di),.ready(dr),.data_i(dinet),
             .eject(de),.accept(da),.data_o(dout),.idle(didle));
 for(genvar u=0;u<36;u=u+1) begin:node
   if((u/6)>=1 && (u/6)<=4 && (u%6)>=1 && (u%6)<=4) begin:endpoint
     localparam integer Z=(u/6-1)*4+(u%6-1);
     wire [17:0] addr=address[Z];
     wire [5:0] target=6'(7+6*int'(addr[16:15])+2*int'(addr[17])+int'(addr[10]));
     wire ok=published && !start && addr[14:11]==15 && {1'b0,addr[9:2]}<extent;
     assign qi[u]=ok && request[Z]; assign grant[Z]=ok && qr[u];
     assign qin[u]={addr,6'(u),target};
     logic pending;
     logic [23:0] hdr;
     assign held[Z]=pending;
     assign qa[u]=!pending || dr[u];
     assign probe[Z]=qe[u] && qa[u];
     assign select_row[Z]=qout[u][21:12];
     always @(posedge clk) begin
       if(reset) pending<=0;
       else if(qa[u]) begin
         pending<=qe[u];
         if(qe[u]) hdr<=qout[u][29:6];
       end
     end
     assign di[u]=pending;
     assign dinet[u]={observed[Z],9'b0,hdr};
     assign response[Z]=de[u]; assign da[u]=take[Z];
     assign payload[Z]={dout[u][1056:33],14'b0,dout[u][23:6]};
   end else begin:border
     assign qi[u]=0;assign qa[u]=0;assign qin[u]=0;
     assign di[u]=0;assign da[u]=0;assign dinet[u]=0;
   end
 end
endmodule
