`timescale 1ns/1ps
// Four enabled stages before multicast and issue. Stalling the command
// stream with its consumer preserves the bypass distance and cache tags.
module npu_panel_pipe(
    input wire clk,reset,start,advance,
    input wire [8:0] mt,nt,ry,rx,cy,cx,
    input wire [12:0] kt,rk,
    input wire [2:0] rr,cc,fill_a,fill_b,use_a,use_b,
    input wire [4:0] rs,rank,
    input wire get_a,get_b,valid,first,last,
    output wire [7:0] reads,output logic [14:0] addr_a,addr_b,
    output wire [10:0] read_tag,
    output wire issue,output logic zero_seed,ending,
    output logic [2:0] select_a,select_b,output logic [7:0] slot
);
    // Order by arrival time. Precompute the eight legal permutations at
    // elaboration. Padding positions keep their rank through all K steps.
    function automatic [5:0] position(input integer r,c,rank_id);
        integer i,d,j;
        begin
            i=1;
            position=0;
            for(d=1;d<=5;d=d+1) begin
                for(j=0;j<d;j=j+1)
                    if(d<r && j<c) begin
                        if(i==rank_id) position={3'(d),3'(j)};
                        i=i+1;
                    end
                for(j=0;j<=d;j=j+1)
                    if(d<c && j<r) begin
                        if(i==rank_id) position={3'(j),3'(d)};
                        i=i+1;
                    end
            end
        end
    endfunction
    wire [5:0] coord[0:15];
    for(genvar r=4;r<=6;r=r+1) begin:row
        for(genvar c=4;c<=6;c=c+1) begin:col
            wire [5:0] lut[0:31];
            for(genvar n=0;n<32;n=n+1) begin:entry
                assign lut[n]=position(r,c,n);
            end
            assign coord[(r-4)*4+c-4]=lut[rank];
        end
    end
    logic [5:0] ij;
    logic [8:0] gy,gx,gy1,gx1;
    logic [2:0] ua,ub,sa,sb,sa1,sb1;
    logic [7:0] prod,col3;
    logic [3:0] v,z,e;
    logic [8:0] ay,bx;
    logic [12:0] al,ah,bl,bh,ap,bp,ak1,ak2,ak3;
    logic [8:0] bx2,bx3;
    logic [1:0] masks[0:3];
    logic [10:0] tags[0:3];
    // Strides mt/nt/kt remain constant throughout a busy command.
    // Address arithmetic is modulo 8192 only after admission proved
    // the live ranges fit. The first request has address and tags zero.
    always @(posedge clk) begin
        if(reset || start) begin
            v<=0; z<=0; e<=0;
            for(integer i=0;i<4;i=i+1) begin
                masks[i]<=start && i==0 ? 2'b11:0;
                tags[i]<=0;
            end
            ay<=0;bx<=0;ak1<=0;
        end else if(advance) begin
            masks[0]<={get_b,get_a};
            tags[0]<={fill_a,fill_b,rs};
            for(integer i=1;i<4;i=i+1) begin
                masks[i]<=masks[i-1]; tags[i]<=tags[i-1];
            end
            ay<=ry+9'(rs[4:2]); bx<=rx+9'(rs[4:2]); ak1<=rk;
            // K changes with each read. A uses row*Kstride + k, B
            // uses k*Nstride + column, both followed by a beat index.
            al<=ay[3:0]*kt; ah<=(13'(ay[8:4])*kt)<<4;
            bl<=ak1[5:0]*nt; bh<=(13'(ak1[12:6])*nt)<<6;
            ak2<=ak1;bx2<=bx;
            ap<=al+ah;bp<=bl+bh;ak3<=ak2;bx3<=bx2;
            addr_a<={ap+ak3,tags[2][1:0]};
            addr_b<={bp+13'(bx3),tags[2][1:0]};

            ij<=coord[{rr[1:0],cc[1:0]}];
            gy<=cy;gx<=cx;ua<=use_a;ub<=use_b;
            gy1<=gy+9'(ij[5:3]);gx1<=gx+9'(ij[2:0]);
            sa<=ua+ij[5:3];sb<=ub+ij[2:0];
            sa1<=sa;sb1<=sb;
            prod<=gy1[7:0]*nt[7:0];col3<=gx1[7:0];
            slot<=prod+col3;select_a<=sa1;select_b<=sb1;
            v<={v[2],v[1] && gy1<mt && gx1<nt,v[0],valid};
            z<={z[2:0],first};e<={e[2:0],last};
        end
    end
    assign zero_seed=z[3];
    assign ending=e[3];
    assign reads=advance ? {{4{masks[3][1]}},{4{masks[3][0]}}}:0;
    assign read_tag=tags[3];
    assign issue=advance && v[3];
    wire unused_upper=rr[2] && cc[2];
endmodule
