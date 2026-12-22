`timescale 1ns/1ps
// Shared integer datapath. bf=1 selects bfloat16, bf=0 binary16.
// RNE only. Subnormals preserved. All NaNs canonical positive quiet.
// Pure combinational primitives. The matrix registers each physical cut in npu_fp_tile.
package npu_fp;
    localparam logic [31:0] QNAN = 32'h7fc0_0000;

    // The 11 gradual-underflow shifts are constants. Form their RNE
    // candidates in parallel so VLM selection and narrowing fit one cut.
    // For normal FP16 the bias change of 112 toggles exponent bit 4.
    function automatic logic [15:0] narrow(input logic bf, input logic [31:0] x);
        logic [7:0] ex;
        logic [23:0] sig;
        logic [14:0] bf_round,normal;
        logic [10:0] sub;
        logic [10:0] choice;
        begin
            ex=x[30:23];
            sig={1'b1,x[22:0]};
            bf_round=x[30:16]+{14'd0,x[15] && (x[16] || |x[14:0])};
            normal={~ex[4],ex[3:0],x[22:13]}+{14'd0,x[12] && (x[13] || |x[11:0])};
            sub=0;
            for(integer j=1;j<=11;j=j+1) begin
                choice=11'(sig>>(13+j))+{10'd0,sig[12+j] && (|(sig & ((24'd1<<(12+j))-1)) ||
                                                     |(sig & (24'd1<<(13+j))))};
                sub=sub | (choice & {11{ex==8'(113-j)}});
            end
            if (&ex && |x[22:0]) narrow=bf ? 16'h7fc0:16'h7e00;
            else if (bf) narrow={x[31],bf_round};
            else if (ex>=143) narrow={x[31],15'h7c00};
            else if (ex>=113) narrow={x[31],normal};
            else narrow={x[31],4'd0,sub};
        end
    endfunction

    function automatic logic [31:0] widen(input logic bf, input logic [15:0] x);
        logic [4:0] exponent;
        logic [9:0] sig;
        integer sh;
        begin
            exponent = x[14:10];
            if (bf) begin
                widen = (&x[14:7] && |x[6:0]) ? QNAN : {x,16'd0};
            end else if (&exponent) begin
                widen = |x[9:0] ? QNAN : {x[15],8'hff,23'd0};
            end else if (exponent != 0) begin
                widen = {x[15], 8'd112 + {3'd0,exponent}, x[9:0],13'd0};
            end else if (|x[9:0]) begin
                sh = 0;
                for (integer i=0; i<10; i=i+1)
                    if (x[i]) sh = 10-i;
                sig = x[9:0] << sh;
                widen = {x[15], 8'(113-sh), sig,13'd0};
            end else begin
                widen = {x[15],31'd0};
            end
        end
    endfunction

    // A 28-bit significand has four extra bits below binary32 precision.
    // Preserve all shifted-out information as the logical OR in bit 0.
    function automatic logic [27:0] jam(input logic [27:0] x, input integer distance);
        logic [27:0] dropped;
        begin
            if (distance <= 0) jam = x;
            else if (distance >= 28) jam = {27'd0,|x};
            else begin
                dropped = x << (28-distance);
                jam = (x >> distance) | {27'd0,|dropped};
            end
        end
    endfunction

    // Exact widened product. Each 16-bit input has at most 11 significant
    // bits. Normalise the inputs before multiplying so even the smallest
    // bfloat16 subnormal is handled without a product rounding boundary.
    function automatic logic [31:0] fma16(input logic bf, input logic [15:0] a, b,
                                          input logic [31:0] c);
        logic [31:0] x, y;
        logic xn, yn, cn, xi, yi, ci, xz, yz, cz, ps, sgn, product_first;
        logic [10:0] xs, ys;
        logic [23:0] cs, pm, large_m, small_m;
        logic [21:0] p;
        logic [27:0] low, norm;
        logic [28:0] mag;
        logic [24:0] rounded;
        integer xe, ye, ce, pe, big_e, small_e, shx, shy, shc, top, unbiased;
        begin
            x = widen(bf,a);
            y = widen(bf,b);
            xn = &x[30:23] && |x[22:0];
            yn = &y[30:23] && |y[22:0];
            cn = &c[30:23] && |c[22:0];
            xi = &x[30:23] && !xn;
            yi = &y[30:23] && !yn;
            ci = &c[30:23] && !cn;
            xz = !(|x[30:0]);
            yz = !(|y[30:0]);
            cz = !(|c[30:0]);
            ps = x[31] ^ y[31];

            if (xn || yn || cn || (xi && yz) || (yi && xz) ||
                ((xi || yi) && ci && (ps != c[31]))) begin
                fma16 = QNAN;
            end else if (xi || yi) begin
                fma16 = {ps,8'hff,23'd0};
            end else if (ci) begin
                fma16 = c;
            end else if (xz || yz) begin
                fma16 = cz ? {ps && c[31],31'd0} : c;
            end else begin
                xs = {|x[30:23],x[22:13]};
                ys = {|y[30:23],y[22:13]};
                cs = {|c[30:23],c[22:0]};
                shx = 0;
                shy = 0;
                shc = 0;
                for (integer i=0; i<11; i=i+1) begin
                    if (xs[i]) shx=10-i;
                    if (ys[i]) shy=10-i;
                end
                for (integer i=0; i<24; i=i+1)
                    if (cs[i]) shc=23-i;
                xe = (|x[30:23] ? int'(x[30:23])-127 : -126) - shx;
                ye = (|y[30:23] ? int'(y[30:23])-127 : -126) - shy;
                ce = (|c[30:23] ? int'(c[30:23])-127 : -126) - shc;
                xs = xs << shx;
                ys = ys << shy;
                cs = cs << shc;
                p = xs * ys;
                pe = xe + ye + (p[21] ? 1 : 0);
                pm = p[21] ? {p,2'd0} : {p[20:0],3'd0};
                product_first = cz || pe > ce || (pe == ce && pm >= cs);
                large_m = product_first ? pm : cs;
                small_m = product_first ? cs : pm;
                big_e = product_first ? pe : ce;
                small_e = product_first ? ce : pe;
                sgn = product_first ? ps : c[31];
                low = jam({small_m,4'd0},big_e-small_e);
                if (ps == c[31]) mag = {1'b0,large_m,4'd0} + {1'b0,low};
                else mag = {1'b0,large_m,4'd0} - {1'b0,low};
                // Near cancellation (distance 0 or 1) is lossless. With
                // larger separations at most one left shift is necessary.
                top = 0;
                for (integer i=0; i<29; i=i+1)
                    if (mag[i]) top = i;
                unbiased = big_e + top - 27;
                if (mag[28]) norm = {mag[28:2],|mag[1:0]};
                else norm = mag[27:0] << (27-top);
                if (unbiased < -126) begin
                    norm = jam(norm,-126-unbiased);
                    unbiased = -126;
                end
                rounded = {1'b0,norm[27:4]} + {24'd0,norm[3] && (norm[4] || |norm[2:0])};
                if (rounded[24]) unbiased = unbiased + 1;
                if (mag == 0) fma16 = 32'd0;
                else if (unbiased > 127) fma16 = {sgn,8'hff,23'd0};
                else if (!(|rounded[24:23])) fma16 = {sgn,8'd0,rounded[22:0]};
                else fma16 = {sgn,8'(unbiased+127),rounded[22:0]};
            end
        end
    endfunction

    // Exponents are biased by 127. A tiny nonzero product stays distinct
    // from zero down to the sticky bit. No product rounding before the add.
    function automatic [4:0] leading(input logic [31:0] v);
        logic [15:0] a;
        logic [7:0] b;
        logic [2:0] d;
        logic e;
        begin
            a=|v[31:16] ? v[31:16]:v[15:0];
            b=|a[15:8] ? a[15:8]:a[7:0];
            d=|b[7:4] ? b[7:5]:b[3:1];
            e=|d[2:1] ? d[2]:d[0];
            leading=!(|b) ? 5'd31:{!(|v[31:16]),!(|a[15:8]),!(|b[7:4]),!(|d[2:1]),!e};
        end
    endfunction
    function automatic [27:0] sticky(input logic [27:0] v,input logic [4:0] d);
        logic [58:0] w;
        begin
            w={v,31'd0}>>d;
            sticky={w[58:32],|w[31:0]};
        end
    endfunction
    function automatic [41:0] decode_pair(input logic [32:0] pair);
        logic bf,an,bn,ai,bi,az,bz;
        logic [15:0] a,b;
        logic [7:0] ax,bx;
        logic [10:0] x,y;
        begin
            {bf,a,b}=pair;
            ax=bf ? a[14:7]:{3'd0,a[14:10]};
            bx=bf ? b[14:7]:{3'd0,b[14:10]};
            x={|ax,bf ? {a[6:0],3'd0}:a[9:0]};
            y={|bx,bf ? {b[6:0],3'd0}:b[9:0]};
            ai=bf ? &ax:&ax[4:0];
            bi=bf ? &bx:&bx[4:0];
            an=ai && |x[9:0];
            bn=bi && |y[9:0];
            az=!(|a[14:0]);
            bz=!(|b[14:0]);
            decode_pair={a[15]^b[15],an || bn || (ai && bz) || (bi && az),
                         ai || bi,az || bz,(|ax ? ax:8'd1)+(bf ? 8'd0:8'd112),
                         (|bx ? bx:8'd1)+(bf ? 8'd0:8'd112),x,y};
        end
    endfunction
    function automatic [67:0] products(input logic [41:0] v);
        logic [3:0] flags;
        logic [7:0] a,b;
        logic [10:0] x,y;
        logic [13:0] d0,d1,d2;
        logic [12:0] d3;
        begin
            {flags,a,b,x,y}=v;
            d0=x*y[2:0]; d1=x*y[5:3]; d2=x*y[8:6]; d3=x*y[10:9];
            products={flags,{1'b0,a}+{1'b0,b},d3,d2,d1,d0};
        end
    endfunction
    function automatic [45:0] halves(input logic [67:0] v);
        logic [12:0] h;
        logic [13:0] d0,d1,d2;
        logic [12:0] d3;
        begin
            {h,d3,d2,d1,d0}=v;
            halves={h,{d3,3'd0}+{2'd0,d2},{d1,3'd0}+{3'd0,d0}};
        end
    endfunction
    function automatic [34:0] combine(input logic [45:0] v);
        combine={v[45:33],{v[32:17],6'd0}+{5'd0,v[16:0]}};
    endfunction
    function automatic [39:0] product_clz(input logic [34:0] v);
        product_clz={v[34:31],leading({v[21:0],10'd0}),v[30:22],v[21:0]};
    endfunction
    function automatic [34:0] normalize_p(input logic [39:0] v);
        logic [3:0] flags;
        logic [4:0] sh;
        logic [8:0] ex;
        logic [21:0] mant;
        begin
            {flags,sh,ex,mant}=v;
            normalize_p={flags,ex<{4'd0,sh} ? 9'd0:ex-{4'd0,sh},mant<<sh};
        end
    endfunction
    // normalize_p placed the leading one at bit 21 (weight 2) and
    // subtracted the left shift from the sum of two biased exponents.
    // Remove one bias and account for that bit's weight: ex - 127 + 1.
    function automatic [44:0] clamp_p(input logic [34:0] v);
        logic s,n,i,z;
        logic [8:0] ex;
        logic [21:0] mant;
        logic [4:0] d;
        begin
            {s,n,i,z,ex,mant}=v;
            // Below exponent 1, shift right by 127-ex. Saturating at 31
            // still preserves any nonzero 28-bit operand as a sticky bit.
            d=ex>=127 ? 0:ex<=96 ? 31:5'd31-ex[4:0];
            clamp_p={s,n,i,z || ex<127 ? 9'd1:ex-9'd126,{mant,6'd0},d};
        end
    endfunction
    function automatic [39:0] denormal_p(input logic [44:0] v);
        denormal_p={v[44:33],sticky(v[32:5],v[4:0])};
    endfunction

    // At equal biased exponent, compare the full significands, including
    // the aligned subnormal product. A zero cancellation is +0 except -0+-0.
    function automatic [73:0] compare_pc(input logic [71:0] v);
        logic ps,pn,pi,cs,cn,ci,first,sign_result;
        logic [8:0] pe,ce,d;
        logic [27:0] pm,cm;
        logic [7:0] e;
        logic [22:0] f;
        begin
            {ps,pn,pi,pe,pm,cs,e,f}=v;
            cn=&e && |f;
            ci=&e;
            ce=|e ? {1'b0,e}:9'd1;
            cm={|e,f,4'd0};
            first={pe,pm}>={ce,cm};
            sign_result=(pi || ci) ? (pi ? ps:cs) : (first ? ps:cs);
            d=pe>=ce ? pe-ce:ce-pe;
            compare_pc={pn || cn || (pi && ci && ps!=cs),pi || ci,sign_result,ps^cs,
                        pe>=ce ? pe:ce,|d[8:5] ? 5'd31:d[4:0],first ? pm:cm,first ? cm:pm};
        end
    endfunction
    function automatic [68:0] align_pc(input logic [73:0] v);
        align_pc={v[73:61],v[55:28],sticky(v[27:0],v[60:56])^{28{v[70]}}};
    endfunction
    // Subtraction uses the complemented small operand from align_pc.
    // Speculate both upper carries. For subtraction discard the carry out.
    function automatic [41:0] sum_pc(input logic [68:0] v);
        logic [14:0] lo,hi,hic;
        begin
            lo={1'b0,v[41:28]}+{1'b0,v[13:0]}+{14'b0,v[65]};
            hi={1'b0,v[55:42]}+{1'b0,v[27:14]};
            hic={1'b0,v[55:42]}+{1'b0,v[27:14]}+15'd1;
            sum_pc={v[68:56],(lo[14] ? hic:hi)^{v[65],14'b0},lo[13:0]};
        end
    endfunction
    function automatic [46:0] sum_clz(input logic [41:0] v);
        sum_clz={v[41:38],leading({v[28:0],3'd0}),v[37:0]};
    endfunction
    function automatic [39:0] normalize_c(input logic [46:0] v);
        logic n,i,s,sub;
        logic [4:0] lz,sh;
        logic [8:0] ex;
        logic [28:0] mag,tmp;
        begin
            {n,i,s,sub,lz,ex,mag}=v;
            // Bit 28 is the carry position, so the new exponent is ex+1-sh.
            // Stop at exponent 1 and let round_c detect a missing hidden bit.
            sh={4'd0,lz}>ex ? ex[4:0]:lz;
            tmp=mag<<sh;
            normalize_c={n,i,s && (i || !sub || |mag),ex+9'd1-{4'd0,sh},
                         tmp[28:2],|tmp[1:0]};
        end
    endfunction
    // Generate the three byte carries and the exponent correction in
    // parallel. This is the only rounding boundary in a K update.
    function automatic [37:0] round_c(input logic [39:0] v);
        logic n,i,s,up;
        logic [8:0] ex;
        logic [27:0] m;
        begin
            {n,i,s,ex,m}=v;
            up=m[3] && (m[4] || |m[2:0]);
            round_c={n,i || ex>=255,s,m[27] ? ex[7:0]:8'd0,up && &m[26:4],
                     up && &m[19:4],up && &m[11:4],up,m[26:4]};
        end
    endfunction
    function automatic [31:0] finish_c(input logic [37:0] v);
        logic n,i,s,ce,ch,cm,cl;
        logic [7:0] e;
        logic [22:0] f;
        begin
            {n,i,s,e,ce,ch,cm,cl,f}=v;
            finish_c=n ? 32'h7fc00000 : i || (e==254 && ce) ? {s,8'hff,23'd0}:
                {s,e+{7'd0,ce},f[22:16]+{6'd0,ch},f[15:8]+{7'd0,cm},f[7:0]+{7'd0,cl}};
        end
    endfunction
endpackage
