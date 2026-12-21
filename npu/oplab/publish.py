"""Publish immutable, self-contained implementation artifacts. Never import a compiler."""
import argparse
import json
from pathlib import Path
from ..isa import ABI,ISA_FILE,load_programs,pack,require,sha,write_json
from ..runtime import DEFAULT_LIB
from ..kernels import generate,Plan
from .coverage import task_for
from .round import describe,SEEDS
from .gate import NumericGate,identity


def read(p):
    return json.loads(p.read_bytes())


def candidate(label,programs,receipt,costs):
    return dict(label=label,roms=[[pack(core).hex() for core in prog] for prog in programs],
                proof=receipt,costs=costs)


def primitives(root):
    summary=read(root/"summary.json")
    require(summary["status"]=="PASS","coverage")
    for row in summary["rows"]:
        if row["status"]!="PASS":
            continue
        task=task_for(row["op"],row["shape"])
        t=read(root/row["file"])
        require(t["status"]=="ANALYTICAL_ESTIMATE" and t["numerical_gate"]=="C_MODEL_AND_ORACLE","primitive gate")
        selected=t["trials"][t["winner"]]
        prog=generate(task,Plan(**selected["plan"]))
        g=NumericGate(task,row["dtype"])(prog)
        require(g==selected["admission"],"primitive evidence drift")
        receipt=dict(status="PASS",library=sha(DEFAULT_LIB),roms=[identity(prog)],
                     dtype=row["dtype"],seeds=[s["seed"] for s in g["samples"]],gate=sha(root/row["file"]))
        yield dict(name=row["op"],dtype=row["dtype"],inputs=list(map(describe,task.inputs)),scratch=[],
                   output=describe(task.output),steps=[dict(op=task.op,args=list(range(len(task.inputs))),attrs=task.attrs)],
                   grade=t["status"],options=[candidate("basic",[prog],receipt,
                                [{k:selected[k] for k in ("cycles","bytes","byte_hops")}])])


def graphs(root,fusion):
    summary=read(root/"summary.json")
    require(summary["status"]=="PASS" and summary["abi"]==ABI,"graph set")
    for trial in summary["cases"]:
        d=root/trial["path"]
        x=read(d/"summary.json")
        require(x["status"]=="PASS" and x["measurement"]=="UNMEASURED","graph")
        contract={k:x[k] for k in ("name","dtype","inputs","scratch","output","steps","grade")}
        contract["options"]=[]
        for label,cost in x["costs"].items():
            if not fusion and len(cost["launches"])==1:
                continue
            path=d/label
            gate=read(path/"gate.json")
            require(cost==read(path/"cost.json") and cost["gate_sha256"]==sha(path/"gate.json")
                    and gate["status"]=="PASS" and gate["bitwise_equivalent"] and gate["dtype"]==x["dtype"]
                    and gate["library"]==sha(DEFAULT_LIB) and gate["isa"]==sha(ISA_FILE),"unproven graph")
            seeds=[s["seed"] for s in gate["samples"]]
            require(seeds==list(SEEDS),"seed drift")
            for r in gate["samples"]:
                require(sha(d/f'{r["seed"]}.in')==r["initial"] and sha(d/f'{r["seed"]}.golden')==r["oracle"],
                        "fixture drift")
            programs=[load_programs(path/f"k{i}") for i in range(len(cost["launches"]))]
            require([identity(p) for p in programs]==gate["roms"],"unverified ROM")
            for i,r in enumerate(cost["launches"]):
                metric=read(path/f"sim{i}"/"summary.json")
                require(metric["status"]=="HYBRID_ESTIMATE" and all(metric[k]==v for k,v in r.items())
                        and all(sha(path/f"k{i}"/f)==h for f,h in metric["program_sha256"].items()),
                        "different ROM priced")
            receipt=dict(status="PASS",library=gate["library"],roms=gate["roms"],
                         dtype=x["dtype"],seeds=seeds,gate=cost["gate_sha256"])
            contract["options"].append(candidate(label,programs,receipt,cost["launches"]))
        yield contract


def publish(basic,ops,out,epoch,fusion):
    records=[*primitives(basic),*graphs(ops,fusion)]
    data=dict(format=1,epoch=epoch,abi=ABI,isa_sha256=sha(ISA_FILE),library=sha(DEFAULT_LIB),
              math="exp.host_float",measurement="UNMEASURED",records=records)
    out.mkdir(parents=True)
    write_json(out/"catalog.json",data)
    checksum=sha(out/"catalog.json")
    (out/"catalog.sha256").write_text(checksum+"\n")
    print(epoch,checksum,len(records),sum(len(r["options"]) for r in records))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("basic",type=Path)
    ap.add_argument("ops",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--epoch",type=int,required=True)
    ap.add_argument("--unfused-only",action="store_true")
    args=ap.parse_args()
    publish(args.basic,args.ops,args.out,args.epoch,not args.unfused_only)
