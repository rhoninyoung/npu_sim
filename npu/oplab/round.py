"""Operator-side release. Execute every candidate before its first performance evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import torch
from ..isa import ABI,ISA_FILE,decode,emit_programs,load_programs,sha,require,write_json
from ..machine import verify
from ..runtime import Device,DEFAULT_LIB
from ..oracle import read_tensor,judge,reference,pack_tensor
from ..kernels import Task,Plan,generate
from ..tune import search
from ..sim.replay import replay,DEFAULT_BINARY
from .gate import identity
from .graphs import cases

SEEDS=(2026,8913,3319)


def region(b):
    return slice(b.base*512,(b.base+b.size)*512)


def describe(b):
    return dict(shape=list(b.shape),base=b.base,blocks=b.size)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tasks(case):
    args=list(case["inputs"])
    for s,out in zip(case["steps"],[*case["intermediates"],case["output"]]):
        t=Task(s["op"],tuple(args[i] for i in s["args"]),out,s["attrs"])
        args.append(out)
        yield t


def start(case,folder,device):
    samples={}
    for seed in SEEDS:
        image,expected=case["sample"](seed)
        baseline=bytearray(image)
        golden=[]
        for t,prog in zip(tasks(case),case["variants"]["serial"]):
            t.check(prog)
            values=[read_tensor(baseline,b,case["dtype"]) for b in t.inputs]
            oracle=reference(t,values)
            device.launch(prog,baseline,case["dtype"])
            judge(read_tensor(baseline,t.output,case["dtype"]),oracle)
            golden.append(bytes(baseline))
        judge(read_tensor(baseline,case["output"],case["dtype"]),expected)
        samples[seed]=(image,expected,golden)
        (folder/f"{seed}.in").write_bytes(image)
        (folder/f"{seed}.golden").write_bytes(pack_tensor(expected))
    return samples


def tune_unfused(case,samples,device,d):
    # Fit the SAME primitives on the exact graph addresses and sample data.
    result=[]
    for index,t in enumerate(tasks(case)):
        def exact(p):
            for image,_,outputs in samples.values():
                start=outputs[index-1] if index else image
                require(device.launch(p,bytearray(start),case["dtype"])==outputs[index],
                        "intermediate differs from checked primitive")
            return dict(status="PASS",samples=len(samples))
        row=search(t,exact,dtype=case["dtype"])
        write_json(d/f"unfused-{index}.json",row)
        result.append(generate(t,Plan(**row["trials"][row["winner"]]["plan"])))
    return result


def admit(case,launches,folder,samples,device):
    folder.mkdir()
    out=case["output"]
    blocks=out.base+out.size
    require(len(launches) in (1,len(case["steps"])),"arity")
    roms=[]
    for i,p in enumerate(launches):
        if len(launches)==1:
            reads=set().union(*(b.blocks() for b in case["inputs"]))
            writes=set(out.blocks())
            verify(p,blocks,reads,writes,writes)
        else:
            list(tasks(case))[i].check(p)
        emit_programs(p,folder/f"k{i}")
        roms.append(identity(p))
    proofs=[]
    try:
        for seed,(initial,expected,states) in samples.items():
            image=bytearray(initial)
            for i,p in enumerate(launches):
                before=bytes(image)
                device.launch(p,image,case["dtype"])
                if len(launches)>1:
                    require(image==states[i],"intermediate mismatch")
                if seed==SEEDS[0]:
                    (folder/f"k{i}.in").write_bytes(before)
                    (folder/f"k{i}.out").write_bytes(image)
            for b in case["inputs"]:
                require(image[region(b)]==initial[region(b)],"mutated input")
            actual=read_tensor(image,out,case["dtype"])
            delta=judge(actual,expected)
            require(image[region(out)]==states[-1][region(out)],"not bitwise equal to unfused reference")
            proofs.append(dict(seed=seed,initial=digest(initial),result=digest(image[region(out)]),
                               oracle=digest(pack_tensor(expected)),**delta))
    except (ValueError,AssertionError) as exc:
        write_json(folder/"gate.json",dict(status="REJECT",error=str(exc)[:900],roms=roms,
                                         priced=False,samples=proofs))
        return False
    write_json(folder/"gate.json",dict(status="PASS",roms=roms,abi=ABI,isa=sha(ISA_FILE),
                exp=device.exp_profile,library=sha(DEFAULT_LIB),dtype=case["dtype"],blocks=blocks,
                samples=proofs,bitwise_equivalent=True))
    return True


def price(folder,mesh):
    gatefile=folder/"gate.json"
    g=json.loads(gatefile.read_bytes())
    require(g["status"]=="PASS" and g["bitwise_equivalent"] and g["library"]==sha(DEFAULT_LIB)
            and g["isa"]==sha(ISA_FILE) and [r["seed"] for r in g["samples"]]==list(SEEDS),"gate closed")
    for i,key in enumerate(g["roms"]):
        require(identity(load_programs(folder/f"k{i}"))==key,"ROM changed after admission")
    launches=[]
    for i in range(len(g["roms"])):
        sim=replay(folder/f"k{i}",folder/f"sim{i}",mesh_binary=mesh,shared_blocks=g["blocks"])
        require(sim["status"]=="HYBRID_ESTIMATE" and sim["measurement"]=="UNMEASURED","profile")
        launches.append({k:sim[k] for k in ("cycles","bytes","dynamic","byte_hops","rounds")})
    result=dict(status="PASS",gate_sha256=sha(gatefile),launches=launches,
                **{k:sum(r[k] for r in launches) for k in ("cycles","bytes","byte_hops","dynamic")})
    write_json(folder/"cost.json",result)
    return result


def qualify(case,parent,mesh):
    d=parent/(case["name"]+"-"+case["dtype"])
    d.mkdir()
    device=Device()
    samples=start(case,d,device)
    variants=dict(case["variants"])
    variants["scheduled"]=tune_unfused(case,samples,device,d)
    # Legal, but changes a framework dtype boundary. Reject even if within tolerance.
    bad=[[w for w in core if decode(w)[0]!="VROUND"] for core in variants["fused_scalar_dma"][0]]
    require(not admit(case,[bad],d/"reject-no-round",samples,device),"missing round escaped")
    try:
        price(d/"reject-no-round",mesh)
    except ValueError as e:
        require(str(e)=="gate closed","unexpected failure")
    else:
        raise ValueError("rejected ROM was priced")
    for label,launches in variants.items():
        require(admit(case,launches,d/label,samples,device),"candidate rejected "+str(d/label))
    costs={label:price(d/label,mesh) for label in variants}
    for seed in SEEDS:
        h={json.loads((d/name/"gate.json").read_bytes())["samples"][SEEDS.index(seed)]["result"]
           for name in variants}
        require(len(h)==1,"variant output drift")
    winner=min(costs,key=lambda n:(costs[n]["cycles"],costs[n]["bytes"],costs[n]["byte_hops"],n))
    report=dict(name=case["name"],dtype=case["dtype"],inputs=list(map(describe,case["inputs"])),
                output=describe(case["output"]),scratch=list(map(describe,case["intermediates"])),
                steps=case["steps"],winner=winner,costs=costs,rejected=["reject-no-round"],
                status="PASS",measurement="UNMEASURED",grade="HYBRID_ESTIMATE")
    write_json(d/"summary.json",report)
    print(d.name,winner,[(k,v["cycles"]) for k,v in costs.items()],flush=True)
    return report


def main(out,basic,mesh):
    torch.set_num_threads(1)
    b=json.loads((basic/"summary.json").read_bytes())
    require(b["status"]=="PASS" and b["eligible"]*5>=4*b["total"]>0,"basic threshold")
    out.mkdir(parents=True)
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(lambda x:qualify(x,out,mesh),cases()))
    write_json(out/"summary.json",dict(status="PASS",abi=ABI,base=sha(basic/"summary.json"),
        grade="HYBRID_ESTIMATE",measurement="UNMEASURED",seeds=SEEDS,
        cases=[dict(path=r["name"]+"-"+r["dtype"],winner=r["winner"]) for r in rows]))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--basic",type=Path,required=True)
    ap.add_argument("--mesh",type=Path,default=DEFAULT_BINARY)
    args=ap.parse_args()
    main(args.out,args.basic,args.mesh)
