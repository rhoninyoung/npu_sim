"""Pre-layout, ASAP7 multi-corner register-to-register probes for native MMA.PANEL."""
import argparse
import re
import subprocess
from pathlib import Path

from ..isa import require, sha, write_json
from ..panel.timing import geometry
from . import asap7
from .gemm_cost.ppa import body


def probes():
    # Keep the real selector, including the row-dependent limit on columns.
    source=Path("npu/tile/npu_isa_array.sv").read_text()
    side=source[source.index("    function automatic"):source.index("    wire [63:0] schedule")]
    shape="""module top(input clk,input [9:0] m,n,input [1:0] steps,output reg [5:0] out);
    reg [9:0] y,x;
    reg [1:0] q;
    always @(posedge clk) begin y<=m; x<=n; q<=steps; end
""" + side + """
    always @(posedge clk) out<={rows,cols};
endmodule"""
    yield "shape",shape
    yield "division",shape.replace(side,"""
    function automatic [2:0] side(input integer d, input logic allow_six);
        integer pad4,pad5,pad6;
        begin
            pad4=((d+3)/4)*4;
            pad5=((d+4)/5)*5;
            pad6=((d+5)/6)*6;
            if(allow_six && pad6<pad4 && pad6<pad5) side=6;
            else side=pad5<pad4 ? 5:4;
        end
    endfunction
    wire fixed_panel=q==1 || (q==2 && (y==4 || x==4));
    wire swap=side(y,1'b1)==6 && side(x,1'b1)==6 && x<=6 && y>12 && y<=20;
    wire [2:0] rows=fixed_panel || swap ? 3'd4:side(y,1'b1);
    wire [2:0] cols=fixed_panel ? 3'd4:side(x,rows!=6);
""")
    # One scalar path with the real fused operation. Model source selection
    # with register arrays. This excludes routing, multicast and tag decode.
    yield "stage0", """module top(input clk,input [127:0] aa,bb,input [511:0] vlm,
    input [31:0] bypass,input [12:0] sel,output reg [31:0] out);
""" + body + """
    reg [127:0] a,b;
    reg [511:0] v;
    reg [31:0] old;
    reg [12:0] s;
    always @(posedge clk) begin
        a<=aa; b<=bb; v<=vlm; old<=bypass; s<=sel;
        out<=fma16(s[12],a[s[2:0]*16+:16],b[s[5:3]*16+:16],
                   s[11] ? 32'd0:s[10] ? v[s[9:6]*32+:32]:old);
    end
endmodule"""
    # Exact data width per source. No FIFO, address, repeater or wire RC.
    for bits in (1024,2048):
        yield f"return{bits}", f"""module top(input clk,grant,send,input [{bits-1}:0] data,
                                      output reg [{bits-1}:0] out);
    reg [{bits-1}:0] first;
    always @(posedge clk) begin
        if(grant) first<=data;
        if(send) out<=first;
    end
endmodule"""


def probe(work,sta,name,rtl,flags,corners,*,abc_options=""):
    src=work/f"{name}.sv"
    src.write_text(rtl)
    net=work/f"{name}.v"
    script=work/f"{name}.ys"
    script.write_text(f"""read_verilog -sv {src}
synth -top top -noabc
dfflibmap {flags}
abc {abc_options} {flags} -constr {work}/load.constr
stat {flags}
splitnets -ports
clean -purge
write_verilog -noattr -noexpr -nodec {net}
""")
    log=work/f"{name}.log"
    with log.open("w") as f:
        subprocess.run([asap7.YOSYS,"-s",script],stdout=f,stderr=subprocess.STDOUT,check=True)
    area=float(re.findall(r"Chip area.*?:\s*([0-9.]+)",log.read_text())[-1])
    # Keep exactly the same TT-mapped netlist for the slow and fast checks.
    timing={c:analyze(work,sta,name,net,c,paths) for c,paths in corners.items()}
    print(name, {c:r["setup_ns"] for c,r in timing.items()}, area, flush=True)
    return dict(cell_area_lib_units=area,net=sha(net),source=sha(src),corners=timing)


def analyze(work,sta,name,net,corner,paths):
    tcl=work/f"{name}-{corner}.tcl"
    read_libs="\n".join(f"read_liberty {lib}" for lib in paths)
    # ASAP7's native unit is ps. Keep the summary in ns and explicitly
    # verify the command units and the 7 ns period change (90% usable).
    tcl.write_text(f"""{read_libs}
read_verilog {net}
link_design top
report_units
create_clock -name core -period 1000 [get_ports clk]
set_clock_uncertainty -setup 100 [get_clocks core]
set_load 3.0 [all_outputs]
report_checks -from [all_registers -clock_pins] -to [all_registers -data_pins] -path_delay max -digits 5
report_checks -from [all_registers -clock_pins] -to [all_registers -data_pins] -path_delay min -digits 5
create_clock -name core -period 8000 [get_ports clk]
set_clock_uncertainty -setup 800 [get_clocks core]
report_checks -from [all_registers -clock_pins] -to [all_registers -data_pins] -path_delay max -digits 5
exit
""")
    report=work/f"{name}-{corner}.sta"
    with report.open("w") as f:
        subprocess.run([sta,"-no_init","-exit",tcl],stdout=f,stderr=subprocess.STDOUT,check=True)
    text=report.read_text()
    require("Error:" not in text and "Warning:" not in text, f"Check {report}")
    return dict(**parse_slack(text),report=sha(report))


def parse_slack(text):
    units={line.strip() for line in text.splitlines()}
    require({"time 1ps","capacitance 1fF"}<=units, "Unexpected OpenSTA units")
    values=re.findall(r"([-0-9.]+)\s+slack \((?:MET|VIOLATED)\)",text)
    require(len(values)==3,"Expected two setup checks and one hold check")
    setup,hold,slow=(float(v)/1000 for v in values)
    require(abs(slow-setup-6.3)<0.00001,"Inconsistent STA period or uncertainty")
    return dict(setup_ns=setup,hold_ns=hold,setup_125MHz_ns=slow)


def verify_shape(work):
    bench=work/"bench.sv"
    bench.write_text("""module bench;
    reg clk=0;
    reg [1:0] steps;
    reg [9:0] y,x;
    wire [5:0] out;
    top dut(clk,y,x,steps,out);
    always #1 clk=~clk;
    initial begin
        for(integer q=1;q<=3;q=q+1)
            for(integer i=1;i<=256;i=i+1)
                for(integer j=1;i*j<=256;j=j+1) begin
                    y=i;x=j;steps=q;
                    repeat(2) @(negedge clk);
                    $display("%0d %0d",out[5:3],out[2:0]);
                end
        $finish;
    end
endmodule
""")
    expected=[geometry(y,x,q)[:2] for q in (1,2,3) for y in range(1,257) for x in range(1,256//y+1)]
    for name in ("shape","division"):
        obj=work/(name+".vvp")
        subprocess.run(["iverilog","-g2012","-o",obj,work/(name+".sv"),bench],check=True)
        rows=subprocess.check_output(["vvp",obj],text=True).splitlines()
        require([tuple(map(int,r.split())) for r in rows if "$finish" not in r]==expected,"selector")
    return len(expected)


def run(work,sta):
    flags=asap7.mapping_flags()
    corners={c:asap7.libraries(c) for c in asap7.PVT}
    work.mkdir(parents=True)
    (work/"load.constr").write_text(asap7.CONSTRAINTS)
    results={name:probe(work,sta,name,rtl,flags,corners) for name,rtl in probes()}
    write_json(work/"summary.json",dict(technology=asap7.provenance(),sta=sha(sta),probes=results,
               clock_ns=[1,8],setup_uncertainty_ns=[0.10,0.80],selector_cases=verify_shape(work),
               scope="ASAP7 predictive register-to-register probes only, no interconnect, macros or CTS"))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("sta",type=Path)
    args=ap.parse_args()
    run(args.out,args.sta)
