"""ASAP7 reg-to-reg timing for a registered K slice and its FP32 feedback path."""
import argparse
import re
import subprocess
from pathlib import Path

from ..isa import require, sha, write_json
from ..tensor import ACCUMULATE_LATENCY, PRODUCT_LATENCY, STAGES
from . import asap7
from .panel_sta import probe, probes


def lane(*,feedback=False,shared_enable=False):
    # Preserve the selectable 8x A/B and 16x VLM sources of stage0. A
    # local CE and individual valid bits gate each cut just as in the tile.
    # Use the actual integer functions, not an arithmetic cost estimate.
    code = Path("npu/float/npu_fp.sv").read_text()
    funcs = code[code.index("    // Exponents are biased"):code.index("endpackage")]
    fire = """    reg go;
    reg [15:0] occupied;
    wire [15:0] ce=occupied & {16{go}};""" if shared_enable else "    reg [15:0] ce;"
    enable = "occupied<=valid; go<=enable;" if shared_enable else "ce<=valid & {16{enable}};"
    return """module top(input clk,enable,input [15:0] valid,
    input [127:0] aa,bb,input [511:0] vlm,input [12:0] sel,
    input [31:0] previous,output wire [31:0] out);
""" + funcs + """
    reg [127:0] a,b;
    reg [511:0] v;
    reg [12:0] s;
    reg [31:0] old;
""" + fire + """
    reg [32:0] p0;
    reg [31:0] seed[0:8];
    reg [41:0] p1;
    reg [67:0] p2;
    reg [45:0] p3;
    reg [34:0] p4;
    reg [39:0] p5;
    reg [34:0] p6;
    reg [44:0] p7;
    reg [39:0] p8;
    reg [73:0] c1;
    reg [68:0] c2;
    reg [41:0] c3;
    reg [46:0] c4;
    reg [39:0] c5;
    reg [37:0] c6;
    reg [31:0] result;
    always @(posedge clk) begin
        a<=aa; b<=bb; v<=vlm; old<=previous; s<=sel;
        """ + enable + """
        if(ce[0]) begin
            p0<={s[12],a[s[2:0]*16+:16],b[s[5:3]*16+:16]};
            seed[0]<=s[11] ? 32'd0:s[10] ? v[s[9:6]*32+:32]:""" + ("result" if feedback else "old") + """;
        end
        for(integer j=1;j<9;j=j+1)
            if(ce[j]) seed[j]<=seed[j-1];
        if(ce[1]) p1<=decode_pair(p0);
        if(ce[2]) p2<=products(p1);
        if(ce[3]) p3<=halves(p2);
        if(ce[4]) p4<=combine(p3);
        if(ce[5]) p5<=product_clz(p4);
        if(ce[6]) p6<=normalize_p(p5);
        if(ce[7]) p7<=clamp_p(p6);
        if(ce[8]) p8<=denormal_p(p7);
        if(ce[9]) c1<=compare_pc({p8,seed[8]});
        if(ce[10]) c2<=align_pc(c1);
        if(ce[11]) c3<=sum_pc(c2);
        if(ce[12]) c4<=sum_clz(c3);
        if(ce[13]) c5<=normalize_c(c4);
        if(ce[14]) c6<=round_c(c5);
        if(ce[15]) result<=finish_c(c6);
    end
    assign out=result;
endmodule
"""


def verify_cuts(rtl):
    """Fail if a scalar timing boundary drifts from the synthesizable array."""
    tile=Path("npu/float/npu_fp_tile.sv").read_text().split("begin:pipeline",1)[1]
    widths=re.findall(r"reg \[(\d+):0\] ([pc]\d+)\[0:15\]\[0:255\];",tile)
    for width,stage in widths:
        require(f"reg [{width}:0] {stage};" in rtl,f"width drift at {stage}")
    require(len(widths)==PRODUCT_LATENCY+ACCUMULATE_LATENCY-2,"unexpected pipeline shape")
    ops=re.findall(r"if \(valid\[7\*k(?:\+(\d+))?\]\) for .*?\n\s+(\w+)\[.*?<=(\w+)\(",tile)
    cuts=re.findall(r"if\(ce\[(\d+)\]\) (\w+)<=(\w+)\(",rtl)
    expected=[(str(int(i or 0)+1),"result" if dst=="partial" else dst,op)
              for i,dst,op in ops]
    require(cuts==expected and len(cuts)==len(widths)+1,"timing probe and tile disagree")
    return dict(tile=sha("npu/float/npu_fp_tile.sv"),functions=sha("npu/float/npu_fp.sv"),
                operations=[op for _,_,op in cuts])


def conversion():
    code=Path("npu/float/npu_fp.sv").read_text()
    return code[code.index("    function automatic logic [15:0] narrow"):
                code.index("    function automatic logic [31:0] widen")]


def pack_path(vlm):
    """Isolate either the ordinary VLM-to-input register or the result FIFO write."""
    impl=conversion()
    if vlm:
        return """module top(input clk, en,bf, input [511:0] x,input [3:0] sel,output reg [15:0] y);
""" + impl + """
reg ce,mode;
reg [511:0] z;
reg [3:0] s;
always @(posedge clk) begin
    z<=x;ce<=en;mode<=bf;s<=sel;
    if(ce) y<=narrow(mode,z[32*s+:32]);
end
endmodule"""
    return """module top(input clk,en,bf, input [31:0] x,output reg [15:0] y);
""" + impl + """
reg ce,mode;
reg [31:0] z;
always @(posedge clk) begin
    z<=x; ce<=en; mode<=bf;
    if (ce) y<=narrow(mode,z);
end
endmodule"""


def prove_narrow(work):
    # Independent variable-shift specification. Compare all FP32 bit
    # patterns for both dtypes, including signed zero and canonical NaNs.
    src=work/"narrow_equiv.sv"
    src.write_text("""module top(input bf,input [31:0] x,output different);
""" + conversion() + """
    wire [7:0] e=x[30:23];
    wire [31:0] m={8'd0,1'b1,x[22:0]};
    wire [4:0] d=e>=113 ? 5'd13:5'd30-e[4:0];
    wire [31:0] bits=m>>d;
    wire [31:0] lost=m<<(32-d);
    wire increment=lost[31] && (bits[0] || |lost[30:0]);
    wire [15:0] truncated=e>=113 ? {x[31],e[4:0]-5'd16,x[22:13]}:{x[31],bits[14:0]};
    wire [15:0] expected=(&e && |x[22:0]) ? (bf ? 16'h7fc0:16'h7e00):
        bf ? x[31:16]+(x[15] && (x[16] || |x[14:0])):
        e>=143 ? {x[31],15'h7c00}:e<102 ? {x[31],15'd0}:truncated+increment;
    assign different=narrow(bf,x)!=expected;
endmodule
""")
    log=work/"narrow_equiv.log"
    with log.open("w") as f:
        subprocess.run([asap7.YOSYS,"-p",f"read_verilog -sv {src}; prep -top top; "
                        "sat -verify -prove different 0 -show-inputs"],
                       stdout=f,stderr=subprocess.STDOUT,check=True)
    require("SUCCESS!" in log.read_text(),"FP32 narrowing proof")
    return dict(status="PASS",patterns=2**33,source=sha(src),log=sha(log))


def run(work, sta):
    work.mkdir(parents=True)
    (work/"load.constr").write_text(asap7.CONSTRAINTS)
    flags=asap7.mapping_flags()
    corners={c:asap7.libraries(c) for c in asap7.PVT}
    proof=prove_narrow(work)
    # The slow corner penalizes the series NOR5/NAND5 on the enabled
    # lane. Re-map that probe without those cells. Do not relax the SDC.
    options="-dont_use NOR5* -dont_use NAND5*"
    enabled=lane(feedback=True,shared_enable=True)
    boundaries=verify_cuts(enabled)
    designs={"narrow":pack_path(False),"vlm":pack_path(True),
             "stage0":dict(probes())["stage0"],"lane":lane(),
             "feedback":lane(feedback=True),"unrestricted":enabled,"enabled":enabled}
    results={name:probe(work,sta,name,src,flags,corners,
                        abc_options=options if name=="enabled" else "")
             for name,src in designs.items()}
    require(results["enabled"]["source"]==results["unrestricted"]["source"],
            "different RTL used for mapping comparison")
    passed=all(min(row["setup_ns"],row["hold_ns"])>=0
               for name in ("lane","feedback","enabled","narrow","vlm") for row in results[name]["corners"].values())
    write_json(work/"summary.json",dict(status="PASS" if passed else "FAIL",
        boundaries=boundaries,narrow_equivalence=proof,technology=asap7.provenance(),sta=sha(sta),probes=results,
        enabled_mapping=options,clock_ns=1,setup_uncertainty_ns=0.10,product_latency=PRODUCT_LATENCY,
        recurrence=ACCUMULATE_LATENCY,tile_latency=STAGES,
        scope="One registered lane, local enables. No wire RC, shared control tree, SRAM, CTS or array timing."))
    require(passed,"ASAP7 FMA setup/hold regression")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("sta",type=Path)
    args=ap.parse_args()
    run(args.out,args.sta)
