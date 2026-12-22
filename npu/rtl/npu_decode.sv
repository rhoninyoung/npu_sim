`timescale 1ns/1ps
// NPU v0.3, 64-bit experimental commands. Independent of the Python encoder.
// Addresses are 512-byte indices, never byte addresses. LOOP/VFIL use the full low word.
module npu_decode (
    input wire [63:0] word,
    output wire [7:0] op, d, a, b,
    output wire [15:0] l, s,
    output reg illegal,
    output reg [15:0] vr, vw,
    output reg [7:0] ar, aw,
    output reg local_read, local_write
);
    assign {op,d,a,b,l,s} = word;
    wire lo_set = |word[31:0];
    wire [15:0] vd = 16'b1 << d[3:0];
    wire [15:0] va = 16'b1 << a[3:0];
    wire [15:0] vb = 16'b1 << b[3:0];
    wire [7:0] cd = 8'b1 << d[2:0];
    wire [7:0] ca = 8'b1 << a[2:0];
    always @* begin
        illegal = 0;
        vr = 0;
        vw = 0;
        ar = 0;
        aw = 0;
        local_read = 0;
        local_write = 0;
        case (op)
            1,2: begin // DMA, token 0..3. A completed input is exposed only by WAIT.
                illegal = d >= 4 || a != 0 || b != 0 || l >= 16384;
                local_read = op == 2;
            end
            3: illegal = d >= 4 || word[47:0] != 0;
            16,17,18: begin // LDS, STS, VST
                illegal = d >= (op == 17 ? 8 : 16) || a != 0 || b != 0 || l >= 16384 || s != 0;
                if (op == 16) begin
                    local_read = 1;
                    vw = vd;
                end else begin
                    local_write = 1;
                    if (op == 17) ar = cd;
                    else vr = vd;
                end
            end
            32,33: begin // MMA.Z, MMA
                illegal = d >= 8 || a >= 16 || b >= 16 || lo_set;
                vr = va | vb;
                if (op == 33) ar = cd;
                aw = cd;
            end
            34: begin // ACC2V
                illegal = d >= 16 || a >= 8 || b != 0 || lo_set;
                ar = ca;
                vw = vd;
            end
            35: begin // V2ACC
                illegal = d >= 8 || a >= 16 || b != 0 || lo_set;
                vr = va;
                aw = cd;
            end
            48,49,50,51,52: begin // VADD VSUB VMUL VMAX VMIN
                illegal = d >= 16 || a >= 16 || b >= 16 || lo_set;
                vr = va | vb;
                vw = vd;
            end
            53,54,55,56,60,61,62: begin // VEXP VRCP VRSQRT VTRANS VROUND VROW VCOL
                illegal = d >= 16 || a >= 16 || b != 0 || lo_set;
                vr = va;
                vw = vd;
            end
            57,58,63: begin // VRSUM VRMAX VZERO_TAIL
                illegal = d >= 16 || a >= 16 || b == 0 || b > 16 || lo_set;
                vr = va;
                vw = vd;
            end
            59: begin // VFIL
                illegal = d >= 16 || a != 0 || b != 0;
                vw = vd;
            end
            64: illegal = d != 0 || a != 0 || b != 0 || l < 2 || s == 0;
            216: illegal = d != 0 || {a,b} == 0 || l == 0 || s == 0;
            255: illegal = word[55:0] != 0;
            default: illegal = 1;
        endcase
    end
endmodule
