"""Reprice exact operator ROMs with the existing NPU model, without changing any baseline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from npu.bench import CASES, square128_inputs
from npu.isa import emit_programs, load_programs, require, sha, write_json, ISA_FILE, ABI
from npu.kernels import generate, Plan, standalone, BINARY, MATRIX
from npu.oplab.coverage import OPS, task_for
from npu.oplab.gate import NumericGate, identity
from npu.oplab.publish import primitives, graphs
from npu.oracle import make_image, judge, read_tensor, reference, random_inputs
from npu.runtime import BUILD, DEFAULT_LIB, Device
from npu.sim.replay import DEFAULT_BINARY, replay, estimate
from npu.tune import search

OPERATORS=ROOT/"runs/operators"
SUITE=ROOT/"runs/qualification"
EXTRA=sorted((MATRIX|{"swiglu","score_softmax"})-set(OPS))


def read(path):
    return json.loads(path.read_bytes())


def task(op, shape):
    if op in OPS and shape!="wide":
        return task_for(op,shape)
    m,k,n={"aligned":(32,48,64),"tail":(37,49,61),"wide":(256,128,128)}[shape]
    inputs=[(m,k)]
    a={}
    if op in MATRIX or op=="score_softmax":
        inputs.append((n,k) if op.startswith("linear") or op=="score_softmax" else (k,n))
        if "bias" in op:
            inputs.append((n,))
        if op=="score_softmax":
            a["value"]=0.125
    elif op in BINARY or op=="swiglu":
        inputs.append((m,k))
    elif op in ("scale","offset"):
        a["value"]=0.25
    elif op in ("rms_norm","layer_norm"):
        inputs.extend([(k,)]*(1 if op=="rms_norm" else 2))
        a["eps"]=1e-5
    return standalone(op,inputs,**a)


def verify_release():
    catalog=OPERATORS/"release-2/catalog.json"
    require(sha(catalog)==catalog.with_suffix(".sha256").read_text().strip(),"catalog checksum")
    x=read(catalog)
    require(x["abi"]==ABI and x["isa_sha256"]==sha(ISA_FILE) and x["library"]==sha(DEFAULT_LIB),
            "different ABI or library")
    records=[*primitives(OPERATORS/"basics"),*graphs(OPERATORS/"ops",True)]
    require(json.loads(json.dumps(records))==x["records"],"catalog differs from gated schedules")
    return sha(catalog)


def numerical(t,dtype,shape,d):
    if shape!="wide" and t.op in OPS:
        file=OPERATORS/"basics"/f"{t.op}-{dtype}-{shape}.json"
        s=read(file)
        origin=str(file.relative_to(ROOT))
    else:
        s=search(t,dtype=dtype)
        write_json(d/"search.json",s)
        origin="search.json"
    win=s["trials"][s["winner"]]
    p=generate(t,Plan(**win["plan"]))
    gate=NumericGate(t,dtype)
    require(gate(p)==win["admission"],"admission drift")
    dt,seed,image,expected=gate.samples[0]
    require(dt==dtype and seed==2026,"sample")
    return p,image,expected,origin,win["cycles"],len(s["trials"])


def run_job(job):
    out,kind,op,dtype,shape=job
    case=f"{op}-{dtype}-{shape}"
    d=out/case
    d.mkdir()
    prior=None
    proxy=None
    count=None
    name=op
    if kind=="graph":
        folder=OPERATORS/"ops"/f"{op}-{dtype}"
        rpt=read(folder/"summary.json")
        winner=rpt["winner"]
        src=folder/winner
        gate=read(src/"gate.json")
        require(gate["status"]=="PASS" and gate["bitwise_equivalent"] and len(gate["roms"])==1,"fusion")
        p=load_programs(src/"k0")
        require(identity(p)==gate["roms"][0],"graph identity")
        image=bytearray((src/"k0.in").read_bytes())
        golden=(src/"k0.out").read_bytes()
        require(sha(src/"k0.out")==sha(OPERATORS/"rtl"/folder.name/"shared.bin"),"graph RTL")
        inputs=[v["shape"] for v in rpt["inputs"]]
        output=rpt["output"]["shape"]
        prior=rpt["costs"][winner]["cycles"]
        origin=str(src.relative_to(ROOT))
        count=len(rpt["costs"])
        proof=gate["samples"]
    else:
        if kind=="suite":
            name,dt,shapes,attrs=CASES[op]
            require(dt==dtype,"dtype")
            t=standalone(name,shapes,**attrs)
            folder=SUITE/"kernels"/op
            rpt=read(folder/"verdict.json")
            src=folder/f'trial-{rpt["feedback"]["winner"]:02}'
            prior=read(src/"sim/summary.json")["cycles"]
            p=load_programs(src/"program")
            image=bytearray((src/"input.bin").read_bytes())
            gold=(src/"cmodel/shared.bin").read_bytes()
            if op=="square128":
                xs,expected=square128_inputs()
            else:
                xs=random_inputs(t,dt,2026)
                expected=reference(t,xs)
            require(image==make_image(t,xs,dt),"different reference input")
            origin=str(src.relative_to(ROOT))
            count=len(rpt["trials"])
        else:
            t=task(op,shape)
            p,image,expected,origin,proxy,count=numerical(t,dtype,shape,d)
        t.check(p)
        golden=Device().launch(p,image.copy(),dtype)
        if kind=="suite":
            require(golden==gold,"reference result drift")
        proof=[judge(read_tensor(golden,t.output,dtype),expected,exact=(op=="square128"))]
        output=list(t.output.shape)
        inputs=[list(x.shape) for x in t.inputs]
    emit_programs(p,d/"program")
    (d/"input.bin").write_bytes(image)
    subprocess.run([BUILD/"npu-sim",dtype,d/"program",d/"input.bin",d/"cmodel"],check=True)
    require((d/"cmodel/shared.bin").read_bytes()==golden,"CLI numerical mismatch")
    proxy_info=estimate(p)
    require(proxy is None or proxy_info["cycles"]==proxy,"proxy drift")
    info=replay(d/"program",d/"sim",shared_blocks=len(image)//512,compare_trace=[d/"cmodel/trace.csv"])
    require(info["status"]=="HYBRID_ESTIMATE" and (prior is None or info["cycles"]==prior),"feedback drift")
    entry=dict(case=case,kind=kind,name=name,dtype=dtype,shape=shape,inputs=inputs,output=output,
               origin=origin,proof=proof,program=identity(p),cycles=info["cycles"],proxy=proxy_info["cycles"],
               input_sha256=sha(d/"input.bin"),output_sha256=sha(d/"cmodel/shared.bin"),candidates=count)
    write_json(d/"evidence.json",entry)
    print(case,info["cycles"],flush=True)
    return entry


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--wide-only",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(1)
    out=args.out.resolve()
    out.mkdir(parents=True)
    catalog=verify_release()
    jobs=[]
    for op in [*OPS,*EXTRA]:
        for dt in ("fp16","bf16"):
            for shape in (("wide",) if args.wide_only else ("aligned","tail")):
                jobs.append((out,"basic" if op in OPS else "composite",op,dt,shape))
    if not args.wide_only:
        for r in read(OPERATORS/"ops/summary.json")["cases"]:
            op,dt=r["path"].rsplit("-",1)
            jobs.append((out,"graph",op,dt,"graph"))
        jobs.extend((out,"suite",name,details[1],"suite") for name,details in CASES.items())
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(run_job,jobs))
    write_json(out/"index.json",dict(catalog=catalog,library=sha(DEFAULT_LIB),mesh=sha(DEFAULT_BINARY),
                                     isa=sha(ISA_FILE),abi=ABI,status="PASS",cases=results))


if __name__=="__main__":
    main()
