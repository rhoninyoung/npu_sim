`timescale 1ns/1ps
// M16 N16 K16 TensorCore. Like D6/D7, each registered stage performs one
// ordered K update on all 256 sums. One *complete* tile enters per advance.
// Ordinary issue reads FP32 VLM. Reserved panel issue supplies already
// rounded operands in the low half. Both use the same ordered FMA pipeline.
module npu_fp_tile (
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
    output reg [7:0] pending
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

    reg [15:0] valid,mode;
    reg [2:0] dst[0:15];
    reg [4095:0] ap[0:14],bp[0:14];
    reg [8191:0] partial[0:15];
    wire [4095:0] left=packed16 ? in_a[4095:0] : pack16(in_bf16,in_a);
    wire [4095:0] right=packed16 ? in_b[4095:0] : pack16(in_bf16,in_b);
    assign out_valid=rst_n && advance && valid[15];
    assign in_ready=rst_n && advance && (!valid[15] || out_ready);
    assign out_dst=dst[15];
    assign out_bf16=mode[15];
    assign out_acc=partial[15];
    assign out_store=pack16(out_bf16,out_acc);

    // The tail is readable through the writeback bypass on its accepting
    // edge. Keep *all* younger writers visible, even when their tags alias.
    always @* begin
        pending=0;
        for (integer s=0; s<16; s=s+1)
            if (valid[s] && (s<15 || !out_ready || !advance)) pending[dst[s]]=1'b1;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            valid<=0;
        end else if (in_ready) begin
            valid<={valid[14:0],in_valid};
            mode<={mode[14:0],in_bf16};
            if (in_valid) begin
                dst[0]<=in_dst;
                ap[0]<=left;
                bp[0]<=right;
                partial[0]<=outer(in_bf16,left,right,
                                  in_zero ? 8192'd0 : in_acc,0);
            end
            for (integer k=1; k<16; k=k+1) begin
                if (valid[k-1]) begin
                    dst[k]<=dst[k-1];
                    if (k<15) begin
                        ap[k]<=ap[k-1];
                        bp[k]<=bp[k-1];
                    end
                    partial[k]<=outer(mode[k-1],ap[k-1],bp[k-1],partial[k-1],k);
                end
            end
        end
    end
endmodule
