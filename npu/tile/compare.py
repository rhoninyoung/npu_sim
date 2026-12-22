"""Relate the pipelined core edge trace to the exploratory profile, same ROM identity."""
import argparse
import csv
from collections import defaultdict, Counter
from pathlib import Path
import json
import re
from ..isa import require,sha,write_json


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def local_report(root):
    out=root/"local"
    captures=[]
    for key in ("iverilog","verilator"):
        s=(root/"logs"/f"local-{key}.log").read_text()
        mark=re.search(r"LOCAL_PASS (.*)",s)
        require(mark,"local test marker")
        captures.append({k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",mark[1])})
    require(captures[0]==captures[1] and captures[0]["faults"]==1,"independent simulator disagreement")
    write_json(out/"summary.json",dict(status="PASS",simulators=["Icarus","Verilator"],**captures[0]))


def compare(root):
    out=root/"array-compare"
    out.mkdir()
    square128=root/"array16/square128"
    array=json.loads((square128/"summary.json").read_bytes())
    ref=root/"kernels/square128"
    winner=json.loads((ref/"verdict.json").read_bytes())["feedback"]["winner"]
    trial=ref/f"trial-{winner:02}"
    sim=json.loads((trial/"sim/summary.json").read_bytes())
    require(array["input_sha256"]==sha(trial/"input.bin") and array["shared_sha256"]==sha(trial/"cmodel/shared.bin")
            and sha(square128/"shared.bin")==sha(root/"regression/overlap/expected.bin"),"128³ image mismatch")
    require(array["program_sha256"]==[sim["program_sha256"][f"c{c:02}.bin"] for c in range(16)],"128³ ROM mismatch")
    group=defaultdict(list)
    for row in read_csv(square128/"issue.csv"):
        group[int(row["core"])].append(row)
    ordered=read_csv(trial/"sim/core.csv")
    fixed={"LDS":32,"STS":16}
    prior={}
    accounts=[Counter() for _ in range(16)]
    rows=[]
    for r in ordered:
        c,seq=int(r["core"]),int(r["seq"])
        actual=group[c][seq]
        require(all(actual[k]==r[k] for k in ("core","seq","pc","word")),"issue mismatch")
        edge,tick=int(actual["cycle"]),int(r["issue"])
        prev,op=prior.get(c,(-1,""))
        body=fixed.get(op,0)
        gap=edge-prev-1-body
        require(gap>=0,"overlapping blocking unit")
        acct=accounts[c]
        acct["issued"]+=1
        if body:
            acct[op.split(".")[0]]+=body
        if gap:
            if op in ("LDS","STS"):
                category="memory_or_wait" if r["op"]=="WAIT" else "memory_extra"
            elif r["op"] in ("MMA","STS","EXIT"):
                category="matrix_dependency"
            elif r["op"]=="WAIT":
                category="wait_only"
            else:
                category="other"
            acct[category]+=gap
        prior[c]=(edge,r["op"])
        rows.append((c,seq,r["pc"],r["word"],r["op"],tick,edge,edge-tick,body,gap))
    with (out/"paired.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["core","seq","pc","word","op","profile_issue","rtl_edge","edge_minus_profile","previous_body","additional_gap"])
        w.writerows(rows)
    ends=[prior[c][0]+1 for c in range(16)]
    require(max(ends)==array["cycles"] and all(sum(a.values())==e for a,e in zip(accounts,ends)),"edge accounting")
    require(array["issued"]==len(ordered)==sim["dynamic"] and array["data"]==sim["df_beats"]
            and array["scatter"]+array["gather"]==sim["dma_beats"],"traffic mismatch")
    critical=ends.index(max(ends))
    report=dict(status="PASS",scope="same ROM and data; different core and transport contracts; no physical calibration",
                rtl_edges=ends,rtl_critical=critical,rtl_critical_cost=dict(accounts[critical]),
                rtl_total=array["cycles"],profile_total=sim["cycles"],profile_critical=sim["critical_core"],
                profile_ends=sim["core_ends"],accounts=list(map(dict,accounts)),issue_pairs=len(rows),
                measured_frequency=None,clock_conversion=None)
    write_json(out/"summary.json",report)
    print(critical,accounts[critical],array["cycles"],sim["cycles"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--local",action="store_true")
    a=parser.parse_args()
    (local_report if a.local else compare)(a.root)
