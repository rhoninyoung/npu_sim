"""Compare independent predictions with every observed edge in the valid-program suite."""
import argparse
import csv
import json
import os
from pathlib import Path
from .cycles import write
from ..tensor import STAGES
from ..isa import sha,require,write_json,load_programs,decode


def check_identity(base,hw):
    rom=base/"program"
    require([sha(rom/f"c{i:02}.bin") for i in range(16)]==hw["program_sha256"],"ROM drift")
    require(hw["input_sha256"]==sha(base/"input.bin") and
            hw["shared_sha256"]==sha(base/"expected.bin")==sha(base/"shared.bin"),"image drift")
    if "matrix_sha256" in hw:
        require(sha(base/"matrix.csv")==hw["matrix_sha256"],"matrix trace drift")
    programs=load_programs(rom)
    with (base/"issue.csv").open() as f:
        for row in csv.DictReader(f):
            c,pc=int(row["core"]),int(row["pc"])
            require(0<=c<hw["cores"] and 0<=pc<len(programs[c]) and
                    int(row["word"],16)==programs[c][pc],"issue/ROM mismatch")


def one(base,out,cores):
    # Generate *before* opening the timing trace or RTL summary.
    estimate=write(base/"program",(base/"input.bin").stat().st_size//512,cores,out)
    with (out/"predicted.csv").open() as f:
        predicted=list(csv.DictReader(f))
    with (base/"issue.csv").open() as f:
        observed=list(csv.DictReader(f))
    require(len(predicted)==len(observed)==estimate["issued"],"issue count mismatch")
    for i,(a,b) in enumerate(zip(predicted,observed)):
        require(all(a[k]==b[k] for k in ("cycle","core","seq","pc")),f"event {i} differs in {base}: {a} vs {b}")
    with (out/"matrix.csv").open() as f:
        expected=[(int(r["cycle"]),int(r["core"]),int(r["acc"]),r["stages"]) for r in csv.DictReader(f)]
    with (base/"matrix.csv").open() as f:
        actual=sorted((int(r["cycle"]),int(r["core"]),int(r["acc"]),r["stages"]) for r in csv.DictReader(f))
    require(expected==actual,"matrix writeback cycle, tag or valid mask mismatch")
    hw=json.loads((base/"summary.json").read_bytes())
    require(hw["status"]=="PASS" and hw["cores"]==cores,"missing functional proof")
    check_identity(base,hw)
    for key,n in estimate.items():
        require(n==hw[key],f"{base} {key} model={n} rtl={hw[key]}")
    return dict(case=os.path.relpath(base,out.parents[1]),cores=cores,**estimate,
                matrix_writes=len(actual),latency=STAGES,
                trace_sha256=sha(base/"issue.csv"),prediction_sha256=sha(out/"predicted.csv"))


def account(base,cycles):
    """Conservative attribution from issue edges. Never split inseparable gaps."""
    with (base/"issue.csv").open() as f:
        issued=list(csv.DictReader(f))
    c=min(int(r["core"]) for r in issued if int(r["cycle"])==cycles-1)
    costs=dict(issue=0,loads=0,stores=0,matrix=0,wait_load=0,wait_store=0,memory=0,ambiguous=0)
    last=-1
    previous=""
    live={}
    for row in issued:
        if int(row["core"])!=c:
            continue
        op,args=decode(int(row["word"],16))
        tick=int(row["cycle"])
        field,fixed={"LDS":("loads",32),
                     "STS":("stores",16)}.get(previous,("issue",0))
        costs[field]+=fixed
        gap=tick-last-1-fixed
        require(gap>=0,"local memory interval")
        if op=="WAIT":
            kind=live.pop(args[0])
            costs["ambiguous" if previous in ("LDS","STS") else kind]+=gap
        elif op in ("MMA","STS","EXIT") and previous not in ("LDS","STS"):
            costs["matrix"]+=gap
        else:
            require(not gap or previous in ("LDS","STS"),"unexpected stalls")
            costs["memory"]+=gap
        if op in ("TDMA_LD","TDMA_ST"):
            live[args[0]]="wait_load" if op=="TDMA_LD" else "wait_store"
        costs["issue"]+=1
        last,previous=tick,op
    require(not live and sum(costs.values())==cycles,"edge cost coverage")
    return dict(core=c,**costs)


def main(root):
    out=root/"correlation"
    out.mkdir()
    rows=[]
    for c in (1,16):
        for dt in ("fp16","bf16"):
            rows.append(one(root/f"array{c}"/dt,out/f"c{c}-{dt}",c))
    for dt in ("fp16","bf16"):
        rows.append(one(root/"array-aot"/dt/"rtl",out/f"aot-{dt}",16))
    rows.append(one(root/"array16/square128",out/"square128",16))
    for d in sorted((root/"array-rerank").glob("*/summary.json")):
        rows.append(one(d.parent,out/d.parent.name,16))
    rows.append(one(root/"array-search/winner",out/"winner",16))
    for case,kind in (("square128","picked"),("tail","picked"),("tail","previous")):
        rows.append(one(root/"early-store"/case/kind,out/f"stream-{case}-{kind}",16))
    require(len(rows)==14,"missing RTL cases")
    for row in rows:
        row["critical"]=account(root/row["case"],row["cycles"])
    report=dict(status="PASS",scope="pipelined npu_array only; valid GEMM programs; no VCS or device timing",
                compared_issues=sum(r["issued"] for r in rows),cycle_mismatches=0,rows=rows,
                model_sha256=sha(Path(__file__).with_name("cycles.py")))
    write_json(out/"summary.json",report)
    print(report["compared_issues"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    main(ap.parse_args().root.resolve())
