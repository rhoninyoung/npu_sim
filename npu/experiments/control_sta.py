"""Run TT-mapped ASAP7 checks on the actual collective control modules."""
import argparse
from pathlib import Path
from ..isa import require, sha, write_json
from . import asap7
from .panel_sta import probe, probes, verify_shape


def designs():
    yield "shape",dict(probes())["shape"]
    bounds=Path("npu/panel/npu_panel_bounds.sv").read_text()
    yield "legal",bounds+"""
module top(input clk, input [55:0] cmd, input [16:0] limit, output reg [9:0] result);
    reg [55:0] descriptor;
    reg [16:0] blocks;
    wire ok;
    wire [8:0] groups;
    npu_panel_bounds dut(.clk,.descriptor,.blocks,.ok,.groups);
    always @(posedge clk) begin
        descriptor<=cmd; blocks<=limit; result<={ok,groups};
    end
endmodule
"""


    pipe=Path("npu/panel/npu_panel_pipe.sv").read_text()
    yield "addresses_and_group",pipe+"""
module top(input clk, input [115:0] commands, output reg [65:0] result);
    reg [115:0] d;
    wire [65:0] signals;
    npu_panel_pipe dut(clk,d[115],d[114],d[113],
        d[112:104],d[103:95],d[94:86],d[85:77],d[76:68],d[67:59],
        d[58:46],d[45:33],d[32:30],d[29:27],d[26:24],d[23:21],d[20:18],d[17:15],
        d[14:10],d[9:5],d[4],d[3],d[2],d[1],d[0],
        signals[65:58],signals[57:43],signals[42:28],signals[27:17],
        signals[16],signals[15],signals[14],signals[13:11],signals[10:8],signals[7:0]);
    always @(posedge clk) begin d<=commands; result<=signals; end
endmodule
"""


def run(out,sta):
    out.mkdir(parents=True)
    (out/"load.constr").write_text(asap7.CONSTRAINTS)
    corners={c:asap7.libraries(c) for c in asap7.PVT}
    results={name:probe(out,sta,name,rtl,asap7.mapping_flags(),corners,
                       abc_options="-dont_use NOR5* -dont_use NAND5*") for name,rtl in designs()}
    # The division implementation is only a functional reference.
    (out/"division.sv").write_text(dict(probes())["division"])
    comparisons=verify_shape(out)
    ok=all(min(c["setup_ns"],c["hold_ns"])>=0
           for path in results.values() for c in path["corners"].values())
    write_json(out/"summary.json",dict(probes=results,clock_ps=1000,setup_uncertainty_ps=100,
               sta=sha(sta),script=sha(__file__),technology=asap7.provenance(),passed=ok,selector_cases=comparisons,
               scope="Local register paths only. No wire RC, CTS, SRAM or whole-core result."))
    require(ok,"negative control slack")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("sta",type=Path)
    args=p.parse_args()
    run(args.out,args.sta)
