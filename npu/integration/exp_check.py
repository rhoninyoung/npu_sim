"""Opt-in VEXP integration experiment. The default 27-opcode DUT is left unchanged."""
import argparse
import csv
import filecmp
import json
import math
from pathlib import Path
import re
import struct
import sys

if __package__:
    from . import check
else:
    import check

HERE,NPU=check.HERE,check.NPU
isa,require,invoke,tool=check.isa,check.isa.require,check.invoke,check.tool


def exp_sources():
    files=[NPU/"exp"/"npu_exp.sv",NPU/"exp"/"npu_exp_lane.sv",HERE/"npu_exp_dispatch.sv"]
    for path in files:
        require(path.is_file(),f"missing experimental source {path}")
    return files


def instrument(out):
    # The default profile, its sources and module dependencies stay independent.
    # Emit the exact experimental DUT to the run directory for review and rebuild.
    text=(HERE/"system_tb.sv").read_text()
    edits=[
        ("npu_vector vec(", "npu_exp_dispatch vec("),
        ("48,49,50,51,52,54,55,", "48,49,50,51,52,53,54,55,"),
        ("integer trace,effects,mma,ram_out,vector_log;",
         "integer trace,effects,mma,ram_out,vector_log,exp_fd;"),
        ('vector_log=$fopen("vector.csv","w");',
         'vector_log=$fopen("vector.csv","w");\n'
         '        exp_fd=$fopen("exp.txt","w");\n'
         '        if (!exp_fd) $fatal(1,"cannot create VEXP observations");'),
        ("vlm[vec_dest]=vec_data;",
         'if (vec_word[63:56]==53) $fdisplay(exp_fd,"%0d %0d %02048h %02048h",'
         'c,vec_origin,vec_a,vec_data);\n                    vlm[vec_dest]=vec_data;'),
        ("$fclose(vector_log);","$fclose(vector_log); $fclose(exp_fd);")
    ]
    for old,new in edits:
        require(text.count(old)==1,"experimental system TB hook changed: "+old)
        text=text.replace(old,new)
    source=out/"experimental_tb.sv"
    source.write_text(text)
    return source


def difference(actual,expected,dtype):
    require(len(actual)==len(expected) and len(actual)%512==0,"invalid RTL image")
    def expand(code):
        if dtype=="fp16":
            return struct.unpack("<e",code.to_bytes(2,"little"))[0]
        return struct.unpack("<f",(code<<16).to_bytes(4,"little"))[0]
    mismatch=nonfinite=0
    examples=[]
    peak=0.0
    for start in range(0,len(actual),512):
        x,y=actual[start:start+512],expected[start:start+512]
        if x==y:
            continue
        for lane,(a,b) in enumerate(zip(struct.unpack("<256H",x),struct.unpack("<256H",y))):
            if a==b:
                continue
            mismatch+=1
            lhs,rhs=expand(a),expand(b)
            if math.isfinite(lhs) and math.isfinite(rhs):
                peak=max(peak,abs(lhs-rhs))
            else:
                nonfinite+=1
            if len(examples)<8:
                examples.append(dict(block=start//512,lane=lane,actual=f"{a:04x}",expected=f"{b:04x}"))
    return dict(different_lanes=mismatch,nonfinite_mismatches=nonfinite,
                max_abs_finite=peak,examples=examples)


def exp_stats(dest,dtype,count,flags):
    oracle=dest/"exp_reference"
    invoke([tool("c++"),"-O2","-std=c++17","-fno-fast-math","-ffp-contract=off",
            *flags,HERE/"exp_reference.cpp","-o",oracle],dest,"exp-build.log")
    summary=json.loads(invoke([oracle,dtype,"exp.txt"],dest,"exp-report.json"))
    require(summary["tiles"]==count,"incomplete exponential observations")
    with (dest/"trace.csv").open() as trace, (dest/"exp.txt").open() as observations:
        for row in csv.DictReader(trace):
            if int(row["word"][:2],16)==53:
                record=observations.readline().split()
                require(record[:2]==[row["core"],row["seq"]],"VEXP issue/writeback mismatch")
        require(not observations.readline(),"extra exponential observations")
    return summary


def run(program_dir,image,expected,dtype,dest,parallel,*,fixed_exp=False):
    require(parallel==16, "fixed M16 N16 K16 pipeline")
    extras=exp_sources()
    programs=isa.load_programs(program_dir)
    size=image.stat().st_size
    require(size==expected.stat().st_size and 0<size<=33554432 and size%512==0,
            "expected a full Shared image")
    blocks=size//512
    launch=check.machine.verify(programs,blocks)
    count=sum(c["ops"].get("VEXP",0) for c in launch["cores"])
    require(count>0,"use check.py for programs without VEXP")
    dest.mkdir(exist_ok=True,parents=True)
    require(not any(dest.iterdir()),"choose an empty output directory")
    check.stage(programs,dest)
    with image.open("rb") as raw,(dest/"input.hex").open("w") as out:
        for _ in range(blocks):
            out.write(raw.read(512)[::-1].hex()+"\n")
    flags=[]
    if fixed_exp:
        flags=["-DNPU_FIXED_EXP=1"]
        model=dest/"npu"
        invoke([tool("c++"),"-std=c++17","-O2","-fno-fast-math","-ffp-contract=off",*flags,
                NPU/"cmodel/model.cpp",NPU/"cmodel/main.cpp","-o",model],dest,"model-build.log")
    else:
        model=check.model_build(dest)
    invoke([model,dtype,program_dir.resolve(),image.resolve(),"cmodel"],dest,"model-run.log")
    reference=(dest/"cmodel/shared.bin").read_bytes()
    check.verify_equal(reference,expected.read_bytes(),"CModel / supplied golden")
    bench=instrument(dest)
    sources=[*check.SOURCES[:-1],*extras,bench]
    invoke([tool("iverilog"),"-g2012","-DNPU_EXPERIMENTAL_EXP","-s","system_tb",f"-Psystem_tb.BLOCKS={blocks}",
            f"-Psystem_tb.LAT={check.STAGES}",
            "-o","sim.vvp",*sources],dest,"rtl-build.log")
    limit=check.watchdog_limit(launch,64)
    log=invoke([tool("vvp"),"sim.vvp",f"+BF={int(dtype=='bf16')}",f"+LIMIT={limit}"],dest,"system.log")
    marker=re.search(r"^SYSTEM_PASS (.+)$",log,re.M)
    require(marker and re.findall(r"^CORE_DONE core=(\d+)",log,re.M)==list(map(str,range(16))),
            "incomplete experimental run")
    metrics={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",marker.group(1))}
    require(metrics["issued"]==launch["dynamic"],"missing issued instructions")
    for name in ("trace.csv","effects.csv"):
        require(filecmp.cmp(dest/name,dest/"cmodel"/name,shallow=False),f"unmatched {name}")
    with (dest/"output.hex").open() as outputs,(dest/"shared.bin").open("wb") as binary:
        for line in outputs:
            require(len(line.strip())==1024,"invalid Shared block")
            binary.write(bytes.fromhex(line)[::-1])
    actual=(dest/"shared.bin").read_bytes()
    diagnostics=exp_stats(dest,dtype,count,flags)
    delta=difference(actual,reference,dtype)
    hashes=[*sources[:-1],HERE/"system_tb.sv",HERE/"exp_reference.cpp",HERE/"check.py",
            HERE/"exp_check.py",isa.ISA_FILE,*sorted((NPU/"cmodel").glob("*.*"))]
    if fixed_exp:
        hashes.append(NPU/"exp/fixed.hpp")
    profile="exp.q56.v1" if fixed_exp else "exp.host_float"
    accepted=actual==reference and (not fixed_exp or diagnostics["different_fp32"]==0)
    report=dict(status="PASS" if accepted else "FAIL",experimental=True,exp_profile=profile,
                scope="VEXP experiment. Acceptance requires matching trace, effects and final Shared.",
                fp32_scope=f"actual RTL inputs vs {profile}, NaNs equivalent",
                abi=isa.ABI,k_parallel=parallel,dtype=dtype,shared_bytes=size,shared_delta=delta,
                exp_diagnostics=diagnostics,cores=16,shared_sha256=isa.sha(dest/"shared.bin"),
                source_sha256={str(s.relative_to(NPU)):isa.sha(s) for s in hashes},
                instrumented_sha256=isa.sha(bench),program_sha256=isa.sha(dest/"program.hex"),
                expected_sha256=isa.sha(expected),input_sha256=isa.sha(image),**metrics)
    isa.write_json(dest/"summary.json",report)
    print(json.dumps({k:v for k,v in report.items() if not k.endswith("sha256")},sort_keys=True))
    check.verify_equal(actual,reference,"experimental RTL / CModel")
    require(accepted,"fixed VEXP lane mismatch")
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program_dir",type=Path)
    parser.add_argument("input_bin",type=Path)
    parser.add_argument("expected_bin",type=Path)
    parser.add_argument("dtype",choices=("fp16","bf16"))
    parser.add_argument("out_dir",type=Path)
    parser.add_argument("--k-par",type=int,choices=(16,),default=16)
    parser.add_argument("--fixed-exp",action="store_true",help="use exp.q56.v1 in CModel and require numeric equality")
    args=parser.parse_args()
    run(args.program_dir,args.input_bin,args.expected_bin,args.dtype,args.out_dir.resolve(),args.k_par,fixed_exp=args.fixed_exp)


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        sys.exit(f"Experimental integration failed: {exc}")
