"""Pre-layout, single-corner register-to-register probes for native MMA.PANEL."""
import argparse
import re
import subprocess
from pathlib import Path

from ..isa import require, sha, write_json
from ..panel.timing import geometry
from .gemm_cost.ppa import body, ref, yosys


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
    wire [2:0] rows=fixed_panel ? 3'd4:side(y,1'b1);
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


def probe(work,sta,name,rtl):
    src=work/f"{name}.sv"
    src.write_text(rtl)
    net=work/f"{name}.v"
    script=work/f"{name}.ys"
    script.write_text(f"""read_verilog -sv {src}
synth -top top -noabc
dfflibmap -liberty {ref}
abc -liberty {ref} -constr {work}/load.constr
stat -liberty {ref}
splitnets -ports
clean -purge
write_verilog -noattr -noexpr -nodec {net}
""")
    log=work/f"{name}.log"
    with log.open("w") as f:
        subprocess.run([yosys,"-s",script],stdout=f,stderr=subprocess.STDOUT,check=True)
    area=float(re.findall(r"Chip area.*?:\s*([0-9.]+)",log.read_text())[-1])
    tcl=work/f"{name}.tcl"
    tcl.write_text(f"""read_liberty {ref}
read_verilog {net}
link_design top
create_clock -name core -period 1.0 [get_ports clk]
set_clock_uncertainty -setup 0.10 [get_clocks core]
set_load 3.0 [all_outputs]
report_checks -from [all_registers -clock_pins] -to [all_registers -data_pins] -path_delay max -digits 5
report_checks -from [all_registers -clock_pins] -to [all_registers -data_pins] -path_delay min -digits 5
create_clock -name core -period 8.0 [get_ports clk]
set_clock_uncertainty -setup 0.80 [get_clocks core]
report_checks -from [all_registers -clock_pins] -to [all_registers -data_pins] -path_delay max -digits 5
exit
""")
    report=work/f"{name}.sta"
    with report.open("w") as f:
        subprocess.run([sta,"-no_init","-exit",tcl],stdout=f,stderr=subprocess.STDOUT,check=True)
    text=report.read_text()
    slack=re.findall(r"([-0-9.]+)\s+slack \((?:MET|VIOLATED)\)",text)
    require(len(slack)==3 and "Error:" not in text,f"STA failed, see {report}")
    result=dict(setup_ns=float(slack[0]),hold_ns=float(slack[1]),cell_area_lib_units=area,
                setup_125MHz_ns=float(slack[2]),
                net=sha(net),source=sha(src),report=sha(report))
    print(name,slack,area,flush=True)
    return result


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
    work.mkdir(parents=True)
    (work/"load.constr").write_text("set_driving_cell INV_X1\nset_load 3.0\n")
    results={name:probe(work,sta,name,rtl) for name,rtl in probes()}
    write_json(work/"summary.json",dict(lib=sha(ref),sta=sha(sta),probes=results,
               clock_ns=[1,8],setup_uncertainty_ns=[0.10,0.80],selector_cases=verify_shape(work),
               scope="TT register-to-register probes only, no interconnect, macros or CTS"))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("sta",type=Path)
    args=ap.parse_args()
    run(args.out,args.sta)
