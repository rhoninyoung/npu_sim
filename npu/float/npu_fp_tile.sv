`timescale 1ns/1ps
// M16 N16 K16. Sixteen spatial K slices, each with 256 fused lanes.
// Products start seven clocks apart along K, independent of the running
// FP32 sum. The default implementation accepts one whole tile per advance.
// REFERENCE is only for the archived standalone descriptor comparison.
module npu_fp_tile #(parameter bit REFERENCE=0,
    localparam integer LAT=REFERENCE ? 16:121
) (
    input  wire clk, rst_n, advance, packed16, in_valid, in_bf16, in_zero,
    output wire in_ready,
    input  wire [2:0] in_dst,
    input  wire [8191:0] in_a, in_b, in_acc,
    output wire out_valid,
    input  wire out_ready,
    output wire out_bf16,
    output wire [2:0] out_dst,
    output wire [8191:0] out_acc,
    output wire [4095:0] out_store,
    output wire [7:0] pending
);
    import npu_fp::*;
    function automatic [4095:0] pack16(input logic bf, input logic [8191:0] x);
        for (integer i=0; i<256; i=i+1)
            pack16[16*i+:16]=narrow(bf,x[32*i+:32]);
    endfunction
    function automatic [8191:0] outer(input logic bf, input logic [4095:0] a,b,
                                    input logic [8191:0] ps, input integer k);
        for (integer m=0; m<16; m=m+1)
            for (integer n=0; n<16; n=n+1)
                outer[32*(16*m+n)+:32]=fma16(bf,a[16*(16*m+k)+:16],
                    b[16*(16*k+n)+:16],ps[32*(16*m+n)+:32]);
    endfunction

    reg [LAT-1:0] valid,mode;
    reg [2:0] dst[0:LAT-1];
    reg [8191:0] partial[0:15];
    wire [4095:0] left=packed16 ? in_a[4095:0] : pack16(in_bf16,in_a);
    wire [4095:0] right=packed16 ? in_b[4095:0] : pack16(in_bf16,in_b);
    assign out_valid=rst_n && advance && valid[LAT-1];
    assign in_ready=rst_n && advance && (!valid[LAT-1] || out_ready);
    assign out_dst=dst[LAT-1];
    assign out_bf16=mode[LAT-1];
    assign out_acc=partial[15];
    assign out_store=pack16(out_bf16,out_acc);

    // The tail can forward on its accepting edge. A younger writer of
    // the same slot still blocks reads. Reduce each slot independently
    // so that stage order introduces no priority chain.
    wire [LAT-1:0] waiting={valid[LAT-1] && !(advance && out_ready),valid[LAT-2:0]};
    for (genvar slot=0; slot<8; slot=slot+1) begin:scoreboard
        wire [LAT-1:0] hits;
        for (genvar s=0; s<LAT; s=s+1) begin:stage
            assign hits[s]=waiting[s] && dst[s]==slot[2:0];
        end
        assign pending[slot]=|hits;
    end
    always @(posedge clk) begin
        if (!rst_n) valid<=0;
        else if (in_ready) begin
            valid<={valid[LAT-2:0],in_valid};
            mode<={mode[LAT-2:0],in_bf16};
            dst[0]<=in_dst;
            for (integer t=1;t<LAT;t=t+1) dst[t]<=dst[t-1];
        end
    end

    if (REFERENCE) begin:descriptor
        reg [4095:0] ap[0:14],bp[0:14];
        always @(posedge clk) if (in_ready) begin
            if (in_valid) begin
                ap[0]<=left;
                bp[0]<=right;
                partial[0]<=outer(in_bf16,left,right,in_zero ? 8192'd0 : in_acc,0);
            end
            for (integer k=1; k<16; k=k+1) if (valid[k-1]) begin
                if (k<15) begin
                    ap[k]<=ap[k-1];
                    bp[k]<=bp[k-1];
                end
                partial[k]<=outer(mode[k-1],ap[k-1],bp[k-1],partial[k-1],k);
            end
        end
    end else begin:pipeline
        // Only the 16 row and 16 column operands needed by a slice
        // traverse its skew line. No replication of the entire A/B tile.
        reg [511:0] ab[0:15][0:105];
        reg [8191:0] seed[0:8];
        function automatic [511:0] gather(input logic [4095:0] a,b,input integer k);
            for (integer j=0;j<16;j=j+1) begin
                gather[16*j+:16]=a[16*(16*j+k)+:16];
                gather[256+16*j+:16]=b[16*(16*k+j)+:16];
            end
        endfunction
        reg [41:0] p1[0:15][0:255];
        reg [67:0] p2[0:15][0:255];
        reg [45:0] p3[0:15][0:255];
        reg [34:0] p4[0:15][0:255];
        reg [39:0] p5[0:15][0:255];
        reg [34:0] p6[0:15][0:255];
        reg [44:0] p7[0:15][0:255];
        reg [39:0] p8[0:15][0:255];
        reg [73:0] c1[0:15][0:255];
        reg [68:0] c2[0:15][0:255];
        reg [41:0] c3[0:15][0:255];
        reg [46:0] c4[0:15][0:255];
        reg [39:0] c5[0:15][0:255];
        reg [37:0] c6[0:15][0:255];
        // Count advances including issue. After 9 + 7*k advances, p8[k]
        // and the matching seed or partial[k-1] are both ready for c1.
        // Each ordered FP32 update takes seven more advances, so the last
        // result takes 9 + 16*7 = 121. A stall must freeze both paths.
        always @(posedge clk) if (in_ready) begin
            if (in_valid) seed[0]<=in_zero ? 8192'd0:in_acc;
            for (integer j=1;j<9;j=j+1)
                if (valid[j-1]) seed[j]<=seed[j-1];
            for (integer k=0;k<16;k=k+1) begin
                if (in_valid) ab[k][0]<=gather(left,right,k);
                for (integer j=1;j<=7*k;j=j+1)
                    if (valid[j-1]) ab[k][j]<=ab[k][j-1];
                if (valid[7*k]) for (integer l=0;l<256;l=l+1)
                    p1[k][l]<=decode_pair({mode[7*k],
                        ab[k][7*k][16*(l/16)+:16],ab[k][7*k][256+16*(l%16)+:16]});
                if (valid[7*k+1]) for (integer l=0;l<256;l=l+1)
                    p2[k][l]<=products(p1[k][l]);
                if (valid[7*k+2]) for (integer l=0;l<256;l=l+1)
                    p3[k][l]<=halves(p2[k][l]);
                if (valid[7*k+3]) for (integer l=0;l<256;l=l+1)
                    p4[k][l]<=combine(p3[k][l]);
                if (valid[7*k+4]) for (integer l=0;l<256;l=l+1)
                    p5[k][l]<=product_clz(p4[k][l]);
                if (valid[7*k+5]) for (integer l=0;l<256;l=l+1)
                    p6[k][l]<=normalize_p(p5[k][l]);
                if (valid[7*k+6]) for (integer l=0;l<256;l=l+1)
                    p7[k][l]<=clamp_p(p6[k][l]);
                if (valid[7*k+7]) for (integer l=0;l<256;l=l+1)
                    p8[k][l]<=denormal_p(p7[k][l]);
                if (valid[7*k+8]) for (integer l=0;l<256;l=l+1)
                    c1[k][l]<=compare_pc({p8[k][l],
                        k==0 ? seed[8][32*l+:32]:partial[k-1][32*l+:32]});
                if (valid[7*k+9]) for (integer l=0;l<256;l=l+1)
                    c2[k][l]<=align_pc(c1[k][l]);
                if (valid[7*k+10]) for (integer l=0;l<256;l=l+1)
                    c3[k][l]<=sum_pc(c2[k][l]);
                if (valid[7*k+11]) for (integer l=0;l<256;l=l+1)
                    c4[k][l]<=sum_clz(c3[k][l]);
                if (valid[7*k+12]) for (integer l=0;l<256;l=l+1)
                    c5[k][l]<=normalize_c(c4[k][l]);
                if (valid[7*k+13]) for (integer l=0;l<256;l=l+1)
                    c6[k][l]<=round_c(c5[k][l]);
                if (valid[7*k+14]) for (integer l=0;l<256;l=l+1)
                    partial[k][32*l+:32]<=finish_c(c6[k][l]);
            end
        end
    end
endmodule
