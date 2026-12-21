"""Freeze the operator denominator before evaluating aligned and tail shapes."""
import argparse
import json
from pathlib import Path
import torch
from ..isa import require,write_json
from ..kernels import BINARY,UNARY,REDUCE,standalone
from ..tune import search

# Primitive lowering set, excluding all explicit composites. A transpose used by
# linear stays part of that one primitive. No credit for a partial dtype/shape.
OPS=tuple(sorted(set(BINARY)|UNARY|REDUCE|{"mm","linear","copy","transpose","offset","scale"}))
DTYPES=("fp16","bf16")
SHAPES=("aligned","tail")


def task_for(op,shape):
    m,k,n=(32,48,64) if shape=="aligned" else (37,49,61)
    x=(m,k)
    shapes=[x]
    attrs={}
    if op=="mm":
        shapes.append((k,n))
    elif op=="linear":
        shapes.append((n,k))
    elif op in BINARY:
        shapes.append(x if shape=="aligned" else (k,))
    elif op in ("layer_norm","rms_norm"):
        shapes.extend([(k,)]*(1 if op=="rms_norm" else 2))
        attrs["eps"]=1e-5
    elif op in ("scale","offset"):
        attrs["value"]=0.25
    return standalone(op,shapes,**attrs)


def main(out):
    torch.set_num_threads(1)
    out.mkdir(parents=True)
    write_json(out/"scope.json",dict(ops=OPS,dtypes=DTYPES,shapes=SHAPES,threshold=0.8,
               policy="all four cells require exact-ROM C-Model + reference before proxy selection"))
    rows=[]
    for op in OPS:
        for dtype in DTYPES:
            for shape in SHAPES:
                t=task_for(op,shape)
                row=dict(op=op,dtype=dtype,shape=shape,inputs=[b.shape for b in t.inputs])
                try:
                    s=search(t,dtype=dtype)
                    require(all(r["admission"]["status"]=="PASS" and len(r["admission"]["samples"])==2
                                for r in s["trials"]),"unverified candidate")
                    path=out/f"{op}-{dtype}-{shape}.json"
                    write_json(path,s)
                    row.update(status="PASS",file=path.name,candidates=len(s["trials"]),winner=s["winner"])
                except (ValueError,AssertionError) as exc:
                    row.update(status="REJECT",reason=str(exc))
                    print("REJECT",op,dtype,shape,str(exc)[:220],flush=True)
                rows.append(row)
    done=[op for op in OPS if all(r["status"]=="PASS" for r in rows if r["op"]==op)]
    total=sum(r.get("candidates",0) for r in rows)
    grade=dict(status="PASS" if len(done)*5>=4*len(OPS) else "BLOCK",complete=done,
               missing=sorted(set(OPS)-set(done)),eligible=len(done),total=len(OPS),
               cells=len(rows),passed_cells=sum(r["status"]=="PASS" for r in rows),
               candidates=total,measurement="UNMEASURED",scope="functional + proxy only")
    write_json(out/"summary.json",dict(**grade,rows=rows))
    print(grade)
    require(grade["status"]=="PASS","graph work held below threshold")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    main(args.output)
