`timescale 1ns/1ps
// The loader holds the saved word and capacity through admission. Split
// each product before addition. Compare full widths before narrowing the
// group count, including 256 groups and K=65535 (4096 K tiles).
module npu_panel_bounds(
    input wire clk, input wire [55:0] descriptor, input wire [16:0] blocks,
    output wire ok, output wire [8:0] groups
);
    logic [8:0] y,x;
    logic [12:0] q;
    logic valid;
    logic [21:0] a[0:2],b[0:2],ab,bc,yq,xq;
    logic [17:0] g[0:2],gg,yx;
    logic [22:0] lhs,rhs;
    logic [23:0] total;
    logic fits;
    always @(posedge clk) begin
        // Stage 1. Check the full descriptor before dropping high bits.
        y<=descriptor[46:38];
        x<=descriptor[30:22];
        q<=descriptor[15:4]+13'(|descriptor[3:0]);
        valid<=descriptor[55:48]==0 && descriptor[37:32]==0 && descriptor[21:16]==0 &&
               descriptor[47:38]>0 && descriptor[47:38]<=256 &&
               descriptor[31:22]>0 && descriptor[31:22]<=256 &&
               descriptor[15:0]!=0 && blocks<=65536;
        // Stages 2-4. The three radix-8 partial products run in parallel.
        for(integer j=0;j<3;j=j+1) begin
            a[j]<=(22'(y[3*j+:3])*q)<<(3*j);
            b[j]<=(22'(x[3*j+:3])*q)<<(3*j);
            g[j]<=(18'(y[3*j+:3])*x)<<(3*j);
        end
        ab<=a[0]+a[1];bc<=b[0]+b[1];gg<=g[0]+g[1];
        yq<=ab+a[2];xq<=bc+b[2];yx<=gg+g[2];
        // Stages 5-6. Each half-plane includes two output blocks per group.
        lhs<=yq+2*yx;
        rhs<=xq+2*yx;
        total<=lhs+rhs;
        fits<=valid && yx<=256 && lhs<=8192 && rhs<=8192;
    end
    assign ok=fits && total<=24'(blocks[16:2]);
    assign groups=yx[8:0];
    // Floor(blocks/4) is exact for a multiple-of-four allocation.
    wire unused_tail=|blocks[1:0];
endmodule
