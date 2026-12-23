`timescale 1ns/1ps
// IEEE binary32 vector arithmetic, nearest ties-to-even, no FTZ/DAZ.
// These operators do not quantize to the 16-bit launch dtype.
package npu_vec_fp;
    import npu_fp::*;

    function automatic logic nan32(input logic [30:0] x);
        nan32 = &x[30:23] && |x[22:0];
    endfunction

    function automatic logic [31:0] extreme(
            input logic [31:0] x, y, input logic maximum);
        logic x_gt_y;
        begin
            if (nan32(x[30:0]) || nan32(y[30:0])) extreme = QNAN;
            else begin
                // Sign ordering gives +0 > -0; negative magnitudes reverse.
                x_gt_y = x[31] != y[31] ? !x[31] :
                         x[31] ? x[30:0] < y[30:0] : x[30:0] > y[30:0];
                extreme = (maximum == x_gt_y) ? x : y;
            end
        end
    endfunction

    function automatic logic signed [9:0] unbiased(input logic [7:0] e);
        unbiased=|e ? $signed({2'b0,e})-10'sd127 : -10'sd126;
    endfunction

    function automatic logic signed [9:0] signed_shift(input logic [4:0] d);
        signed_shift=$signed({5'b0,d});
    endfunction

    // Feed an already normalized magnitude to the matrix RNE packer.
    // Clamp the right shift, retaining the sticky bit even on underflow.
    function automatic logic [39:0] normalized_fp(input logic sign,
            input logic signed [9:0] exp, input logic [27:0] m);
        logic [4:0] d;
        begin
            d=exp>=-126 ? 0 : exp<=-157 ? 31 : 5'(-10'sd126-exp);
            normalized_fp={2'b0,sign,exp>=-126 ? 9'(exp+10'sd127):9'd1,sticky(m,d)};
        end
    endfunction

    function automatic integer leading_zeros(input logic [23:0] x);
        begin
            leading_zeros = 0;
            for (integer i=0;i<24;i=i+1)
                if (x[i]) leading_zeros=23-i;
        end
    endfunction

    // Normal input leading 1 at bit 27, possible carry in bit 28.
    function automatic logic [31:0] pack32(input logic s,
            input integer base_exp, input logic [28:0] m);
        integer top, exp;
        logic [27:0] norm;
        logic [24:0] rounded;
        begin
            top=0;
            for (integer i=0;i<29;i=i+1)
                if (m[i]) top=i;
            exp=base_exp+top-27;
            norm=m[28] ? {m[28:2],|m[1:0]} : m[27:0] << (27-top);
            if (exp < -126) begin
                norm=jam(norm,-126-exp);
                exp=-126;
            end
            rounded={1'b0,norm[27:4]}+{24'd0,norm[3] && (norm[4] || |norm[2:0])};
            if (rounded[24]) exp=exp+1;
            if (m==0) pack32=0;
            else if (exp>127) pack32={s,8'hff,23'd0};
            else if (!(|rounded[24:23])) pack32={s,8'd0,rounded[22:0]};
            else pack32={s,8'(exp+127),rounded[22:0]};
        end
    endfunction

    function automatic logic [31:0] plus32(input logic [31:0] x,y);
        logic [31:0] hi,lo;
        logic [27:0] hs,ls;
        logic [28:0] mag;
        integer he,le;
        begin
            hi = x[30:0] >= y[30:0] ? x : y;
            lo = x[30:0] >= y[30:0] ? y : x;
            if (nan32(hi[30:0]) || nan32(lo[30:0]) ||
                (&hi[30:23] && &lo[30:23] && hi[31]!=lo[31])) plus32=QNAN;
            else if (&hi[30:23]) plus32=hi;
            else if (hi[30:0]==0) plus32={x[31] && y[31],31'd0};
            else begin
                he = |hi[30:23] ? int'(hi[30:23])-127 : -126;
                le = |lo[30:23] ? int'(lo[30:23])-127 : -126;
                hs = {|hi[30:23],hi[22:0],4'd0};
                ls = jam({|lo[30:23],lo[22:0],4'd0},he-le);
                if (hi[31]==lo[31]) mag={1'b0,hs}+{1'b0,ls};
                else mag={1'b0,hs}-{1'b0,ls};
                plus32=pack32(hi[31],he,mag);
            end
        end
    endfunction

    function automatic logic [31:0] times32(input logic [31:0] x,y);
        logic s;
        logic [23:0] xs,ys;
        logic [47:0] p;
        logic [27:0] top;
        integer xe,ye,shx,shy;
        begin
            s=x[31]^y[31];
            if (nan32(x[30:0]) || nan32(y[30:0]) || (&x[30:23] && y[30:0]==0) ||
                (&y[30:23] && x[30:0]==0)) times32=QNAN;
            else if (&x[30:23] || &y[30:23]) times32={s,8'hff,23'd0};
            else if (x[30:0]==0 || y[30:0]==0) times32={s,31'd0};
            else begin
                xs={|x[30:23],x[22:0]};
                ys={|y[30:23],y[22:0]};
                shx=leading_zeros(xs);
                shy=leading_zeros(ys);
                xe=(|x[30:23] ? int'(x[30:23])-127 : -126)-shx;
                ye=(|y[30:23] ? int'(y[30:23])-127 : -126)-shy;
                xs=xs<<shx;
                ys=ys<<shy;
                p=xs*ys;
                top=p[47] ? {p[47:21],|p[20:0]} : {p[46:20],|p[19:0]};
                times32=pack32(s,xe+ye+(p[47]?1:0),{1'b0,top});
            end
        end
    endfunction
    // Restoring division on the normalized significand. Retain 24+4
    // bits, jamming the non-zero remainder before final RNE packing.
    function automatic logic [31:0] recip32(input logic [31:0] x);
        logic [23:0] sig;
        logic [24:0] rem;
        logic [27:0] quotient;
        integer xe, shift;
        begin
            if (nan32(x[30:0])) recip32=QNAN;
            else if (x[30:0]==0) recip32={x[31],8'hff,23'd0};
            else if (&x[30:23]) recip32={x[31],31'd0};
            else begin
                sig={|x[30:23],x[22:0]};
                shift=leading_zeros(sig);
                xe=(|x[30:23] ? int'(x[30:23])-127 : -126)-shift;
                sig=sig<<shift;
                if (sig==24'h800000) begin
                    xe=-xe;
                    rem=25'h0800000;
                end else begin
                    xe=-xe-1;
                    rem=25'h1000000;
                end
                quotient=0;
                for (integer i=27;i>=0;i=i-1) begin
                    if (rem>={1'b0,sig}) begin
                        rem=rem-{1'b0,sig};
                        quotient[i]=1;
                    end
                    if (i!=0) rem=rem<<1;
                end
                quotient[0]=quotient[0] || |rem;
                recip32=pack32(x[31],xe,{1'b0,quotient});
            end
        end
    endfunction

    // Root is obtained by consuming two radicand bits per step.
    // For R=root^2+rem, sqrt(R)>root+1/2 iff rem>root. The exact
    // midpoint would require an integer remainder equal to root+1/4.
    function automatic logic [31:0] sqrt32(input logic [31:0] x);
        logic [23:0] sig, root;
        logic [47:0] radicand;
        logic [25:0] rem, trial;
        logic [24:0] rounded;
        integer xe, shift;
        begin
            if (x[30:0]==0) sqrt32=x;
            else if (x[31] || nan32(x[30:0])) sqrt32=QNAN;
            else if (&x[30:23]) sqrt32=x;
            else begin
                sig={|x[30:23],x[22:0]};
                shift=leading_zeros(sig);
                xe=(|x[30:23] ? int'(x[30:23])-127 : -126)-shift;
                sig=sig<<shift;
                radicand=xe[0] ? {sig,24'd0} : {1'b0,sig,23'd0};
                xe=xe>>>1;
                root=0;
                rem=0;
                for (integer i=23;i>=0;i=i-1) begin
                    rem=(rem<<2)|{24'd0,radicand[2*i+:2]};
                    trial={root,2'b01};
                    root=root<<1;
                    if (rem>=trial) begin
                        rem=rem-trial;
                        root[0]=1;
                    end
                end
                rounded={1'b0,root}+{24'd0,rem>{2'd0,root}};
                // Add the implicit one to the exponent field.
                sqrt32={1'b0,8'(xe+126),23'd0}+{7'd0,rounded};
            end
        end
    endfunction
endpackage
