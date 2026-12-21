`timescale 1ns/1ps
// NPU v0.2. Integer logic only. bf=1 selects bfloat16, bf=0 binary16.
// RNE only. Subnormals preserved. All NaNs canonical positive quiet.
// The arithmetic is combinational and intentionally unpipelined.
package mesh16_fp;
    localparam logic [31:0] QNAN = 32'h7fc0_0000;

    function automatic logic [15:0] narrow(input logic bf, input logic [31:0] x);
        logic [7:0] exponent;
        logic [23:0] sig;
        logic [31:0] shifted;
        logic round_up;
        logic [14:0] payload;
        integer shift;
        begin
            exponent = x[30:23];
            if (&exponent && |x[22:0]) begin
                narrow = bf ? 16'h7fc0 : 16'h7e00;
            end else if (bf) begin
                round_up = x[15] && (x[16] || |x[14:0]);
                narrow = x[31:16] + {15'd0, round_up};
            end else if (exponent >= 143) begin
                narrow = {x[31],15'h7c00};
            end else if (exponent < 102) begin
                narrow = {x[31],15'd0};
            end else begin
                // Normal exponent 113..142. For gradual underflow retain
                // the hidden bit and shift right by 1..11 more positions.
                shift = exponent >= 113 ? 13 : 126 - int'(exponent);
                sig = {1'b1,x[22:0]};
                shifted = {8'd0,sig} << (32-shift);
                payload = exponent >= 113 ? {exponent[4:0]-5'd16, x[22:13]}
                                          : 15'(sig >> shift);
                round_up = shifted[31] && (payload[0] || |shifted[30:0]);
                narrow = {x[31], payload + {14'd0, round_up}};
            end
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
endpackage
