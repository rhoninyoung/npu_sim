"""Check ASAP7 per-core partitions at the 500 MHz development clock. A completed survey may contain violations."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
import subprocess

from ..isa import require, sha, write_json
from . import asap7, core_partitions as cuts

FP = "npu/float/npu_fp.sv"
BASE = FP + " npu/vector/npu_vec_fp.sv npu/vector/npu_vec_sfu.sv npu/vector/npu_vec_alu.sv"
VEC = BASE + " npu/exp/npu_exp.sv npu/exp/npu_exp_lane.sv"
CTRL = "npu/rtl/npu_decode.sv npu/rtl/npu_core_ctrl.sv"
DIRECT = "+strash;&get,-n;&nf;&put;buffer;upsize;dnsize;stime,-p"
# Keep the normal ABC logic optimizations for the paired routers. Only
# change buffer -N from its default to 4 to protect the loaded select nets.
PAIR_MAP = ("+strash;&get,-n;&fraig,-x;&put;scorr;dc2;dretime;strash;&get,-n;"
            "&dch,-f;&nf;&put;buffer,-N,4;upsize;dnsize;stime,-p")
CONTROL = {"ctrl_direct", "issue_direct", "issue_full", "ctrl_external", "issue_external", "issue_pending"}
COMB = {"decode", "packin", "packout"}
CORNERS = ("SS", "TT", "FF")


def design_set(out, *, references=False):
    # Explicit sources keep the experiment independent of untracked build products.
    generated = {**cuts.matrix(), "bridge":cuts.bridge(), "issue_path":cuts.column(1, True),
                 "column1":cuts.column(1), "column2":cuts.column(2)}
    generated["ctrl_external"] = cuts.ctrl_external()
    generated.update({k+"1":v for k,v in cuts.vector()})
    jobs = {
        "local":("npu_local", "npu/tile/npu_local.sv"),
        "ctrl_external":("npu_core_ctrl", f"npu/rtl/npu_decode.sv {out}/ctrl_external.sv", "-G COLLECTIVE=1"),
        "ctrl_direct":("npu_core_ctrl", CTRL, "-G COLLECTIVE=1"),
        "issue_direct":("issue_path", f"{FP} {CTRL} {out}/tags.sv {out}/issue_path.sv"),
        "k16":("chain", f"{FP} {out}/chain.sv", "--no-implicit-memories"),
        "column1":("col1", f"{FP} {out}/column1.sv"),
        "column2":("col2", f"{FP} {out}/column2.sv"),
        "exp_lane":("npu_exp_lane", VEC),
        "vec_alu":("npu_vec_alu", BASE),
        "vec_sfu":("npu_vec_sfu", BASE),
        "vector_full":("npu_vector", BASE+" npu/vector/npu_vector.sv"),
        "dispatch_full":("npu_exp_dispatch", VEC+" npu/vector/npu_vector.sv "
                         "npu/integration/npu_exp_dispatch.sv", "-DNPU_EXPERIMENTAL_EXP"),
        "vector":("npu_vector", f"{BASE} {out}/row1.sv"),
        "dispatch":("npu_exp_dispatch", f"{VEC} {out}/row1.sv {out}/qrow1.sv", "-DNPU_EXPERIMENTAL_EXP"),
        "bridge":("bridge", f"npu/fabric/npu_ni.sv {out}/bridge.sv"),
        "ni":("npu_ni", "npu/fabric/npu_ni.sv"),
        "cache":("npu_panel_cache", "npu/panel/npu_panel_cache.sv"),
        "fifo":("npu_result_fifo", "npu/panel/npu_result_fifo.sv"),
        "pipe":("npu_panel_pipe", "npu/panel/npu_panel_pipe.sv"),
        "bounds":("npu_panel_bounds", "npu/panel/npu_panel_bounds.sv"),
        "decode":("npu_decode", "npu/rtl/npu_decode.sv"),
        "slice":("npu_slice", "npu/fabric/npu_slice.sv"),
        "router30":("npu_xy", "npu/fabric/npu_xy.sv", "-G NODE=7 -G W=30"),
        "router1057":("npu_xy", "npu/fabric/npu_xy.sv", "-G NODE=7 -G W=1057"),
    }
    for key in ("issue_external", "issue_pending"):
        generated[key] = cuts.issue_cut(key=="issue_pending")
        jobs[key] = ("issue_path", f"{FP} npu/rtl/npu_decode.sv {out}/ctrl_external.sv "
                     f"{out}/tags.sv {out}/{key}.sv")
    for name in ("mac", "skew", "tags", "packin", "packout"):
        jobs[name] = (name, f"{FP} {out}/{name}.sv")
    # Combinational math references and the primitive vector mapping are
    # diagnostics. The default survey measures the clocked hardware only.
    if references:
        jobs["vector16"] = jobs["vector_full"]
        for top,source in cuts.arithmetic():
            name = top+"_fast" if top in ("rcp", "rsqrt", "qmul", "exp32_test") else top
            generated[name] = source
            jobs[name] = (top, f"{VEC} {out}/{name}.sv")
    for width in (16,32):
        key = f"local{width}"
        generated[key] = (cuts.read("tile/npu_local").replace("[255:0]", f"[{width-1}:0]")
                          .replace("256'b0", f"{width}'b0"))
        jobs[key] = ("npu_local", f"{out}/{key}.sv")
    return jobs,generated


def direct(name):
    return name in CONTROL or name.endswith("_fast") or name in ("vector", "dispatch", "vector_full", "exp_lane", "dispatch_full")


def gate_map():
    """Structural stress test with a NAND mux and no sizing or fanout buffering."""
    gates = ""
    for op,cell in [('AND','AND2x2'),('OR','OR2x2'),('XOR','XOR2xp5'),('NOT','INVx1')]:
        args = "A" if op=="NOT" else "A,B"
        pins = ".A(A)" if op=="NOT" else ".A(A),.B(B)"
        gates += f"module {chr(92)}$_{op}_ (input {args},output Y); {cell}_ASAP7_75t_R _TECHMAP_REPLACE_({pins},.Y(Y)); endmodule\n"
    gates += """module \\$_MUX_ (input A,B,S,output Y);
    wire sn,x,y;
    INVx1_ASAP7_75t_R i(.A(S),.Y(sn));
    NAND2xp5_ASAP7_75t_R a(.A(A),.B(sn),.Y(x));
    NAND2xp5_ASAP7_75t_R b(.A(B),.B(S),.Y(y));
    NAND2xp5_ASAP7_75t_R c(.A(x),.B(y),.Y(Y));
endmodule
"""
    return gates


def synthesis(w, top, src, opts=""):
    flags = asap7.mapping_flags()
    frontend = f"read_slang -j 1 --top {top} {opts} {src}"
    flow = f"{frontend}\nsynth -top {top} -noabc"
    if w.name in ("vector16", "fabric_pair"):
        # Avoid quadratic SAT searches across independent rows or routers.
        flow += " -noshare"
    if w.name in CONTROL:
        # The generic shift mapper must expand the original 16,384-bit valid vector.
        flow = f"""verilog_defaults -add -unroll-limit 20000
{frontend}
hierarchy -check -top {top}
proc
opt -full
wreduce
opt
memory
opt -full
techmap
opt -fast
check -assert"""
    # Bound the buffer fanout in the row and dispatch cuts. A weak gate
    # driving eight buffer inputs violated max slew in the single row.
    script = DIRECT.replace(";buffer;", ";buffer,-N,4;") if w.name in ("vector","dispatch","dispatch_full") else DIRECT
    options = f"-script {script} " if direct(w.name) else ""
    if w.name=="fabric_pair":
        options = f"-script {PAIR_MAP} "
    mapper = f"abc {options}-dont_use NOR5* -dont_use NAND5* {flags} -constr {w}/load.constr"
    if w.name=="vector16":
        mapper = f"techmap -map {w}/gates.v\nopt_clean"
    return f"""{flow}
dfflibmap {flags}
{mapper}
splitnets -ports
clean -purge
stat
stat {flags}
tee -o {w}/stat.json stat -json
write_verilog -noattr -noexpr -nodec {w}/mapped.v
"""


def timing(w, top, corner, mhz=1000):
    libs = "\n".join(f"read_liberty {lib}" for lib in asap7.libraries(corner))
    reg = w.name not in COMB
    init = """create_clock -name core -period 1000 [get_ports clk]
set ins {}
foreach pin [all_inputs] {if {[get_property $pin name] ne "clk"} {lappend ins $pin}}
""" if reg else """create_clock -name core -period 1000
set ins [all_inputs]
"""
    if mhz != 1000:
        init = init.replace("-period 1000", f"-period {1e6/mhz:.8f}")
    r2r = """puts "BEGIN SETUP"
report_checks -from [all_registers -clock_pins] -to [all_registers -data_pins] -path_delay max -fields {slew capacitance net} -digits 4
report_tns -digits 4
puts "BEGIN HOLD"
report_checks -from [all_registers -clock_pins] -to [all_registers -data_pins] -path_delay min -digits 4
""" if reg else ""
    return f"""{libs}
read_verilog {w}/mapped.v
link_design {top}
report_units
{init}set_clock_uncertainty -setup 100 [get_clocks core]
set_load 3 [all_outputs]
{r2r}puts "BEGIN IO"
set_input_transition 20 $ins
set_input_delay 0 -clock core $ins
set_output_delay 0 -clock core [all_outputs]
check_setup -verbose -no_clock -unconstrained_endpoints -loops
report_checks -path_delay max -fields {{slew capacitance net}} -digits 4
report_tns -digits 4
puts "BEGIN LIMITS"
report_check_types -max_slew -max_capacitance -digits 4
exit
"""


def run_log(command, path):
    with path.open("w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    require(result.returncode == 0, f"Command failed. Inspect {path}")


def file_text(path, value, collect):
    if collect:
        require(path.read_text()==value, f"Inputs changed in {path}")
    else:
        path.write_text(value)


def verify_gates(w):
    """Exhaustive 2-state test of primitive replacements against TT Liberty."""
    cells = " ".join(name+"_ASAP7_75t_R" for name in
                     ("INVx1","AND2x2","OR2x2","XOR2xp5","NAND2xp5","BUFx2"))
    init = [f"read_liberty -ignore_miss_func {p}" for p in asap7.libraries("TT")
            if "_SIMPLE_" in p.name or "_INVBUF_" in p.name]
    (w/"functions.ys").write_text("\n".join(init+[f"select {cells}",
        f"write_verilog -noattr -selected {w}/functions.v"])+"\n")
    run_log([asap7.YOSYS,"-s",w/"functions.ys"],w/"functions.log")
    (w/"check_gates.sv").write_text(r"""module check_gates;
    reg a,b,s;
    wire n,x,y,z,m,copy_a;
    BUFx2_ASAP7_75t_R buf_test(.A(a),.Y(copy_a));
    \$_NOT_ i(a,n);
    \$_AND_ j(a,b,x);
    \$_OR_ k(a,b,y);
    \$_XOR_ l(a,b,z);
    \$_MUX_ q(a,b,s,m);
    initial begin
        for(integer t=0;t<8;t=t+1) begin
            {a,b,s}=t;
            #1;
            if ({n,x,y,z,m,copy_a}!=={~a,a&b,a|b,a^b,s?b:a,a}) $fatal(1,"primitive mismatch");
        end
        $display("PASS gates=6 patterns=8");
    end
endmodule
""")
    run_log(["iverilog","-g2012","-s","check_gates","-o",w/"gates.vvp",w/"functions.v",
             w/"gates.v",w/"check_gates.sv"],w/"compile.log")
    run_log(["vvp",w/"gates.vvp"],w/"gates.log")
    require((w/"gates.log").read_text().strip()=="PASS gates=6 patterns=8","Gate check failed")


def run_sta(w, top, sta, collect, clocks):
    for c in CORNERS:
        for mhz in clocks:
            label = report_label(c, mhz)
            tcl = w/(label+".tcl")
            file_text(tcl, timing(w,top,c,mhz), collect)
            if not collect:
                run_log([sta,"-no_init","-exit",tcl],w/(label+".sta"))


def execute(w, job, sta, collect, clocks):
    w.mkdir(exist_ok=True)
    if w.name=="vector16":
        file_text(w/"gates.v",gate_map(),collect)
        verify_gates(w)
    file_text(w/"load.constr", asap7.CONSTRAINTS, collect)
    file_text(w/"map.ys", synthesis(w,*job), collect)
    if not collect:
        run_log([asap7.YOSYS, "-s", w/"map.ys"], w/"map.log")
    run_sta(w,job[0],sta,collect,clocks)
    print(w.name, flush=True)


def cell_areas():
    # Check stat against independent TT Liberty arithmetic, including all FF bits.
    pattern = r"cell\s*\((\w+)\)\s*\{\s*area\s*:\s*([0-9.]+)"
    return {k:float(v) for lib in asap7.libraries("TT")
            for k,v in re.findall(pattern,lib.read_text())}


def number(text, pattern):
    values = re.findall(pattern, text, re.M)
    require(len(values)==1, f"Expected one occurrence of {pattern}, got {len(values)}")
    return float(values[0])


def summary_area(w, top, lib):
    text = (w/"map.log").read_text()
    require("End of script." in text and "ERROR:" not in text, f"Incomplete mapping {w}")
    # npu_panel_pipe only defines coord for the 3 by 3 grid of sides 4..6.
    # Guard every other front-end warning, including new undriven signals.
    warnings = [line for line in text.splitlines() if line.startswith("Warning:")
                and not line.startswith("Warning: Detected 2 multi-output cells")]
    if w.name=="pipe":
        require(len(warnings)==42 and all("npu_panel_pipe." in line and
                "coord [" in line and "has no driver" in line for line in warnings)
                and "Found and reported 0 problems." in text, "Recheck D8 selector")
    else:
        require(not warnings, f"Unexpected synthesis warnings {w}: {warnings[:3]}")
    modules = json.loads((w/"stat.json").read_text())["modules"]
    require(list(modules)==[chr(92)+top], f"Expected one flattened module {w}")
    stats = next(iter(modules.values()))
    counts = stats["num_cells_by_type"]
    require(not stats["num_memories"] and not stats["num_processes"] and
            sum(counts.values())==stats["num_cells"] and not (counts.keys()-lib.keys()),
            f"Unmapped cells in {w}: {counts.keys()-lib.keys()}")
    ff = {cell:n for cell,n in counts.items() if cell.startswith("DFF")}
    require(bool(ff)==(w.name not in COMB), f"Unexpected register coverage {w}")
    area = number(text,r"Chip area for module .*?: ([0-9.]+)")
    seq = number(text,r"used for sequential elements: ([0-9.]+)")
    for table, value in ((counts,area),(ff,seq)):
        recomputed = sum(lib[cell]*count for cell,count in table.items())
        require(abs(value-recomputed)<0.00001, f"Area mismatch {w}: {recomputed} vs {value}")
    mapping = "primitive" if w.name=="vector16" else "direct" if direct(w.name) else "default"
    if w.name=="fabric_pair":
        mapping = "buffer4"
    return dict(name=w.name,top=top,abc=mapping,
                cells=stats["num_cells"],ff=sum(ff.values()),area_um2=area,seq_um2=seq,
                undriven_coord_bits=len(warnings))


def path_fields(block):
    points = re.findall(r"^(?:Startpoint|Endpoint): (\S+)",block,re.M)
    require(len(points)==2,"Missing timing path")
    return points


def report_label(c, mhz):
    # Preserve the unsuffixed filenames of the archived stage-one run.
    return c if mhz==1000 else f"{c}-{mhz}"


def timing_row(w,c,mhz=1000):
    text = (w/(report_label(c,mhz)+".sta")).read_text()
    require("Error" not in text and "time 1ps" in text and "capacitance 1fF" in text,
            f"Invalid STA output for {w} {c}")
    before,rest = text.split("BEGIN IO")
    io,limits = rest.split("BEGIN LIMITS")
    # Only tie-offs can be excluded. Cross-check individual names in the netlist.
    warnings = re.findall(r"^Warning: (.*)",text,re.M)
    tied = 0
    if warnings:
        tied = int(number(text,r"^Warning: There (?:are|is) (\d+) unconstrained endpoints?\."))
        names = re.findall(r"^  (\S+)$",io.split(warnings[0]+"\n")[1].split("Startpoint:")[0],re.M)
        constants = set(re.findall(r"^  assign (?:\\)?(\S+)\s+= 1'h[01];", (w/"mapped.v").read_text(),re.M))
        require(len(warnings)==1 and len(names)==tied and set(names)<=constants,
                f"Unverified endpoint or warning {w}: {warnings} {set(names)-constants}")
    slack = r"([-0-9.]+)\s+slack \((?:MET|VIOLATED)\)"
    tns = r"^tns ([-0-9.]+)"
    a = h = total = start = end = arrival = depth = ""
    if w.name not in COMB:
        setup,hold = before.split("BEGIN HOLD")
        a,h,total = number(setup,slack),number(hold,slack),number(setup,tns)
        start,end = path_fields(setup)
        arrival = number(setup,r"^\s*([.0-9]+) +data arrival time$")
        cell_pins = re.findall(r"\((\w+_ASAP7_75t_R)\)",setup)
        depth = sum(not pin.startswith("DFF") for pin in cell_pins)
    l1,l2 = limits.split("max capacitance")
    check = r"\s([-0-9.]+) \((?:MET|VIOLATED)\)"
    i,o = path_fields(io)
    worst = number(io,slack)
    # Re-applying input slews changes delays at reconvergent gates. Retain both runs.
    return dict(name=w.name,mhz=mhz,corner=c,setup_ps=a,hold_ps=h,tns_ps=total,
                all_setup_ps=worst,all_tns_ps=number(io,tns),
                slew_margin_ps=number(l1,check),cap_margin_ff=number(l2,check),
                arrival_ps=arrival,comb_cells=depth,tied=tied,start=start,end=end,all_start=i,all_end=o)


def save_csv(path, rows):
    with path.open("w",newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def projection_check(out):
    binary = out/"projection.vvp"
    run_log(["iverilog", "-g2012", "-s", "core_chain_tb", "-o", binary, FP, out/"chain.sv",
             "npu/experiments/core_chain_tb.sv"],out/"iverilog.log")
    run_log(["vvp",binary],out/"projection.log")
    result = (out/"projection.log").read_text().strip()
    require(result.startswith("PASS checked="), "K16 projection failed")
    return result


def issue_check(out, sources):
    # Simulate the exact control and full-width storage used for mapping.
    binary = out/"issue.vvp"
    run_log(["iverilog","-g2012","-s","issue_tb","-o",binary,*sources.split(),
             "npu/experiments/issue_tb.sv"],out/"issue_compile.log")
    run_log(["vvp",binary],out/"issue.log")
    result = (out/"issue.log").read_text().strip()
    require(result=="PASS full issue lanes=256", "Full-width issue test incomplete")
    return result


def buffer_vector(source, dest):
    """Bound data fanout with real BUFx2 trees. The clock stays ideal."""
    cell = "BUFx2_ASAP7_75t_R"
    limit = 6
    connection = re.compile(r"^    \.([ABD])\(([^ )]+) *\)")
    counts = Counter()
    with source.open() as src:
        for line in src:
            m = connection.match(line)
            if m and "'" not in m[2]:
                counts[m[2]] += 1
    require(counts[r"\column[0]"]>1000, "Revisit vector net naming or pin connectivity")
    edges = {}
    leaves = {}
    for root,n in counts.items():
        if n<=limit:
            continue
        levels = []
        while n>limit:
            n = (n+limit-1)//limit
            levels.append(n)
        parents = [root]
        for width in reversed(levels):
            nodes = []
            for j in range(width):
                child = f"stage1_net_{len(edges)}"
                edges[child] = parents[j//limit]
                nodes.append(child)
            parents = nodes
        leaves[root] = parents
    consumed = Counter()
    with source.open() as src, dest.open("w") as dst:
        for line in src:
            if line.startswith("endmodule"):
                for child in edges:
                    dst.write(f"  wire {child};\n")
                for idx,(child,parent) in enumerate(edges.items()):
                    dst.write(f"  {cell} stage1_buf_{idx} (.A({parent} ), .Y({child}));\n")
            m = connection.match(line)
            if m and m[2] in leaves:
                root = m[2]
                child = leaves[root][consumed[root]//limit]
                consumed[root] += 1
                line = line[:m.start(2)]+child+line[m.end(2):]
            dst.write(line)
    require(all(counts[k]==consumed[k] for k in leaves),"Missed gate inputs")
    return len(edges)


def check_tree(source, dest):
    """Collapse every added buffer and compare every original Verilog line."""
    buf = re.compile(r"  BUFx2_ASAP7_75t_R stage1_buf_\d+ \(\.A\((\S+) \), \.Y\((stage1_net_\d+)\)\);")
    load = re.compile(r"^    \.[ABD]\(([^ )]+)")
    roots = {}
    fanout = Counter()
    with dest.open() as stream:
        for line in stream:
            if "stage1_buf_" in line:
                parent,child = buf.fullmatch(line.rstrip()).groups()
                require(child not in roots and (not parent.startswith("stage1_net_") or parent in roots),
                        "Invalid buffer tree")
                roots[child] = roots.get(parent,parent)
                fanout[parent] += 1
            elif line.startswith("    ."):
                m = load.match(line)
                if m and "'" not in m[1]:
                    fanout[m[1]] += 1
    require(max(fanout.values())<=6 and roots.keys()<=fanout.keys(), "Invalid fanout")
    with source.open() as src, dest.open() as dst:
        for line in dst:
            if line.startswith(("  wire stage1_net_", "  BUFx2_ASAP7_75t_R stage1_buf_")):
                continue
            if "stage1_net_" in line:
                line = re.sub(r"stage1_net_\d+",lambda m:roots[m[0]],line)
            require(line==src.readline(), "Vector connectivity differs")
        require(not src.readline(), "Incomplete netlist")
    return len(roots)


def fanout_trial(out, sta, collect, raw, lib, clocks):
    w = out/"fanout6"
    w.mkdir(exist_ok=True)
    source = out/"struct/vector16/mapped.v"
    if not collect:
        buffer_vector(source,w/"mapped.v")
    n = check_tree(source,w/"mapped.v")
    run_sta(w,raw["top"],sta,collect,clocks)
    return dict(raw,name="fanout6",abc="primitive+buffers",cells=raw["cells"]+n,
                area_um2=round(raw["area_um2"]+n*lib["BUFx2_ASAP7_75t_R"],6))


def budget(rows):
    # Keep duplicate timing probes out of the area model. Account for the shared
    # vector source registers once and count the per-core DMA bridge including NI.
    data = {r["name"]:r for r in rows}
    terms = {
        "matrix":dict(mac=4096,skew=512,tags=1,packin=512,packout=256),
        "storage_lsu":dict(column1=-14,column2=15),
        "vector_exp":(dict(dispatch_full=1) if "dispatch_full" in data else
                      dict(fanout6=1,dispatch=16,vector=-16)),
        "controller":dict(ctrl_direct=1),
        "dma":dict(bridge=1),
        "panel":dict(cache=2,fifo=1),
        "local_spm":dict(local=1),
    }
    result = []
    for group,weights in terms.items():
        row = {"group":group, "formula":" ".join(f"{n:+}*{k}" for k,n in weights.items())}
        for metric in ("cells","ff","area_um2","seq_um2"):
            row[metric] = round(sum(factor*data[key][metric] for key,factor in weights.items()),6)
        result.append(row)
    return result


def survey(out, sta, workers, only, collect=False, stage1=False):
    clocks = (1000,813) if stage1 else (500,)
    jobs,generated = design_set(out,references=stage1 or bool(only))
    if stage1 and not only:
        for name in ("vector_full","dispatch_full","vec_sfu","vec_alu","exp_lane"):
            del jobs[name]
    # Combined partitions overlap other area terms. Opt in by name.
    if only and "fabric_pair" in only:
        # Includes both endpoints and three bidirectional router links.
        jobs["fabric_pair"] = ("fabric_pair", f"npu/fabric/npu_ni.sv {out}/bridge.sv "
                               "npu/fabric/npu_xy.sv npu/fabric/npu_slice.sv npu/experiments/fabric_pair.sv")
    if only and "issue_full" in only:
        generated["issue_full"] = cuts.column(16, True)
        jobs["issue_full"] = ("issue_path", f"{FP} {CTRL} {out}/tags.sv {out}/issue_full.sv")
    if only:
        require(set(only)<=jobs.keys(), f"Unknown blocks {set(only)-jobs.keys()}")
        jobs = {name:jobs[name] for name in only}
    sources = {Path(path) for job in jobs.values() for path in job[1].split()}
    for key,source in generated.items():
        path = out/(key+".sv")
        if path in sources:
            file_text(path,source,collect)

    pair_check = None
    if "fabric_pair" in jobs:
        bench = Path("npu/experiments/fabric_pair_tb.sv")
        sources.update((bench, Path("npu/tile/npu_tile.sv")))
        binary = out/"fabric_pair.vvp"
        run_log(["iverilog","-g2012","-s","fabric_pair_tb","-o",binary,
                 *jobs["fabric_pair"][1].split(),bench],out/"fabric_compile.log")
        run_log(["vvp",binary],out/"fabric.log")
        pair_check = (out/"fabric.log").read_text().strip()
        require(pair_check=="PASS fabric planes=3 local_writes=16 local_reads=16 shared_beats=4",
                "Incomplete DMA path check")
    full_issue = None
    if "issue_full" in jobs:
        full_issue = issue_check(out,jobs["issue_full"][1])
        sources.update(map(Path,("npu/experiments/issue_tb.sv","npu/float/npu_fp_tile.sv",
                                 "npu/tile/npu_compute.sv")))

    def folder(name):
        return out/"struct"/name if name=="vector16" else out/name

    if "vector16" in jobs:
        folder("vector16").parent.mkdir(exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda name:execute(folder(name),jobs[name],sta,collect,clocks), jobs))
    projection = projection_check(out) if "k16" in jobs else None
    lib = cell_areas()
    areas = [summary_area(folder(k), jobs[k][0], lib) for k in sorted(jobs)]
    if "vector16" in jobs:
        raw = next(r for r in areas if r["name"]=="vector16")
        areas.append(fanout_trial(out,sta,collect,raw,lib,clocks))
    times = []
    names = [r["name"] for r in areas]
    for name in names:
        for corner in CORNERS:
            rows = [timing_row(folder(name),corner,mhz) for mhz in clocks]
            times.extend(rows)
            if not stage1:
                continue
            ref,goal = rows
            for key in ("setup_ps","all_setup_ps","hold_ps"):
                if ref[key] == "":
                    continue
                delta = 0 if key=="hold_ps" else 1e6/813-1000
                require(abs(goal[key]-ref[key]-delta)<0.05, f"Period check {name}/{corner}/{key}")
    save_csv(out/"area.csv",areas)
    save_csv(out/"timing.csv",times)
    if not only:
        save_csv(out/"budget.csv",budget(areas))
    failing = {f:sorted({r["name"] for r in times if r["mhz"]==f and
               min(r["all_setup_ps"],r["setup_ps"] or 0,r["hold_ps"] or 0,
                   r["slew_margin_ps"],r["cap_margin_ff"])<0}) for f in clocks}
    inputs = sources | {Path(__file__), Path(cuts.__file__), Path("npu/experiments/core_chain_tb.sv"),
                        Path(asap7.__file__), Path(sta)}
    write_json(out/"manifest.json",dict(
        scope="Pre-layout standard-cell partitions only. No extracted wires or CTS.",
        setup_uncertainty_ps=100,hold_uncertainty_ps=0,period_ps=[1e6/f for f in clocks],load_ff=3,input_slew_ps=20,
        projection=projection,full_issue=full_issue,fabric_pair=pair_check,
        technology=asap7.provenance(),failed_screens=failing,
        inputs={str(p):sha(p) for p in inputs},
        gate_check=sha(folder("vector16")/"gates.log") if "vector16" in jobs else None,
        blocks={name:{f:sha(folder(name)/f) for f in
                   (["mapped.v"] + ([] if name=="fanout6" else ["map.ys","map.log","stat.json"]) +
                    [report_label(c,mhz)+ext for c in CORNERS for mhz in clocks for ext in (".tcl",".sta")])}
                for name in names}))
    print(f"Completed {len(areas)} partitions, {len(times)} corner reports. Failed screens: {failing}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path,help="New relative directory under runs/")
    parser.add_argument("sta",type=Path,help="OpenSTA executable")
    parser.add_argument("--jobs",type=int,default=2)
    parser.add_argument("--only",nargs="+",help="Run a subset of the named cuts (no total)")
    parser.add_argument("--stage1",action="store_true",help="Reproduce the archived dual-clock survey")
    args = parser.parse_args()
    require(re.fullmatch(r"runs/[a-zA-Z0-9_./-]+",str(args.out)) and ".." not in args.out.parts,
            "Use a simple relative path below runs/")
    require(args.jobs>0 and args.sta.is_file() and asap7.YOSYS.is_file(),"Check jobs or tool paths")
    args.out.mkdir(parents=True,exist_ok=False)
    survey(args.out,args.sta,args.jobs,args.only,stage1=args.stage1)


if __name__=="__main__":
    main()
