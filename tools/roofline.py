"""Three resource bounds for NPU. Does not change the execution or search model."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from math import prod
import argparse
import csv
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from npu.isa import load_programs, require, sha, write_json, ISA_FILE
from npu.oplab.gate import identity
from npu.kernels import MATRIX,BINARY
from npu.runtime import DEFAULT_LIB
from npu.sim.replay import Profile,DEFAULT_BINARY,prepare
from npu.tensor import MAC_PER_TILE,MMA_II,STAGES
from npu.tile.correlate import account,check_identity

PROFILE=Profile()
SUITE=ROOT/"runs/qualification"
OPERATORS=ROOT/"runs/operators"
PEAK=dict(TDMA=256, LSU=512, VMAT=16*2*MAC_PER_TILE//MMA_II, VP=512, SFU=128, RED=256, PERM=256)


def read(p):
    return json.loads(p.read_bytes())


def maximum(costs):
    value=max(costs.values())
    return value,"+".join(sorted(k for k,v in costs.items() if v==value))


def logical(x):
    """Conventional ideal algorithm, not the instruction expansion. See report for recipes."""
    op=x["name"]
    m,k=x["inputs"][0]
    e=m*k
    y=prod(x["output"])
    volume=2*(sum(map(prod,x["inputs"]))+y)
    work=Counter(TDMA=volume,LSU=volume)
    if op in MATRIX or op in ("score_softmax","mm_bias_gelu_tanh"):
        work["VMAT"]=2*y*k
        if op.startswith("linear") or op=="score_softmax":
            work["PERM"]=prod(x["inputs"][1])
        if len(x["inputs"])==3:
            work["VP"]+=y
        if op=="score_softmax":
            work.update(VP=3*y,SFU=y+m,RED=2*y)
        elif op.endswith("_relu"):
            work["VP"]+=y
        elif op.endswith("_silu"):
            work.update(VP=3*y,SFU=2*y)
        elif op.endswith("_gelu_tanh"):
            work.update(VP=6*y,SFU=2*y)
    elif op in BINARY or op in ("scale","offset","neg","relu"):
        work["VP"]=e
    elif op in ("exp","reciprocal","rsqrt"):
        work["SFU"]=e
    elif op in ("sigmoid","silu","swiglu","tanh","gelu_tanh"):
        work.update(VP=e*dict(sigmoid=2,silu=3,swiglu=4,tanh=4,gelu_tanh=6)[op],SFU=2*e)
    elif op in ("sum","mean","amax"):
        work.update(RED=e,VP=m if op=="mean" else 0)
    elif op=="softmax":
        work.update(VP=2*e,RED=2*e,SFU=e+m)
    elif op in ("rms_norm","layer_norm","residual_rms_norm","residual_layer_norm"):
        if op.startswith("residual"):
            work["VP"]+=e
        if op.endswith("rms_norm"):
            work.update(VP=3*e+2*m,RED=e,SFU=m)
        else:
            work.update(VP=5*e+3*m,RED=2*e,SFU=m)
    elif op=="transpose":
        work["PERM"]=e
    else:
        require(op=="copy","missing ideal recipe")
    costs={k:n/PEAK[k] for k,n in work.items()}
    return work,costs


def services(cores,paths,sim):
    """Reconstruct occupancy from ROM. Latency, waits, hazards and queue delays do not count as II."""
    engines=[]
    for (pcs,ops,dma),core in zip(cores,sim["per_core"]):
        busy=Counter(ISSUE=len(pcs))
        for pc in pcs:
            op=ops[pc][1]
            if op[6]!="FE":
                busy[op[6]]+=op[8]
            if op[6]=="VMAT":
                busy["VMAT_INPUT"]+=1  # One dedicated two-operand read per issue.
            else:
                busy["VLM"]+=op[9]+op[10]
        reported=Counter(core["service"])
        require(busy["ISSUE"]==core["instructions"] and busy["VLM"]==reported["VLM_R"]+reported["VLM_W"],
                "front/VLM accounting")
        for unit in ("LSU","TDMA","VMAT","VP","SFU","PERM","MOV","RED"):
            require(busy[unit]==reported[unit],"service mismatch "+unit)
        engines.append(busy)
    total=sum(engines,Counter())
    chip={k:v/16 for k,v in total.items()}
    per_core={k:max(c[k] for c in engines) for k in total}
    wire=Counter()
    for burst,path in paths.items():
        require(bool(path),"empty XY path")
        for link in [(-1,path[0][0]),*path,(path[-1][1],-1)]:
            wire[link]+=4
    require(len(paths)*512==sim["bytes"] and sum(len(p) for p in paths.values())*512==sim["byte_hops"],
            "traffic mismatch")
    per_core["DF"]=max(wire.values())
    return chip,per_core


def row(folder,x):
    path=folder/x["case"]
    require(x==read(path/"evidence.json"),"evidence mismatch")
    sim=read(path/"sim/summary.json")
    require(sim["profile"]==asdict(PROFILE) and sim["status"]=="HYBRID_ESTIMATE" and
            sim["measurement"]=="UNMEASURED" and sim["cycles"]==x["cycles"] and sim["rounds"]>0,"timebase")
    require(sim["trace_sha256"]==sha(path/"sim/trace.csv")==sha(path/"cmodel/trace.csv"),"ROM/trace mismatch")
    require(sha(path/"cmodel/shared.bin")==x["output_sha256"] and sha(path/"input.bin")==x["input_sha256"],
            "image drift")
    require(sha(DEFAULT_BINARY)==sim["mesh_sha256"] and all(sha(ROOT/n)==h for n,h in sim["source_sha256"].items()),
            "model drift")
    with (path/"sim/iterations.csv").open() as f:
        last=list(csv.reader(f))[-1]
    require(list(map(int,last))==[sim["rounds"],0,x["cycles"]],"fixed point")
    prog=load_programs(path/"program")
    require(identity(prog)==x["program"] and all(sha(path/"program"/n)==h for n,h in sim["program_sha256"].items()),
            "ROM drift")
    work,ideal=logical(x)
    chip,mapped=services(*prepare(prog,PROFILE),sim)
    actual=x["cycles"]
    outputs=prod(x["output"])
    crit=sim["critical_core"]
    c=sim["per_core"][crit]
    stalls=c["stalls"]
    require(actual==c["instructions"]+sum(stalls.values())==max(sim["core_ends"]),"stalls")
    result={k:x[k] for k in ("case","name","kind","dtype","shape","inputs","output","cycles","proxy","origin","program")}
    result.update(active=sum(s["instructions"]>1 for s in sim["per_core"]),logical_bytes=work["TDMA"],
                  dma_bytes=sim["bytes"],byte_hops=sim["byte_hops"],dma_amplification=sim["bytes"]/work["TDMA"],
                  actual_outputs_per_cycle=outputs/actual,matmul_flops=work["VMAT"],matrix_flops_per_cycle=work["VMAT"]/actual,
                  critical_core=crit,critical_issue=c["instructions"],critical_stalls=stalls,wait=stalls.get("WAIT",0),
                  raw=stalls.get("RAW",0),rounds=sim["rounds"],candidates=x["candidates"],
                  evidence=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))
    for label,r in (("ideal",ideal),("chip",chip),("mapped",mapped)):
        floor,limiter=maximum(r)
        result.update({label+"_cycles":floor,label+"_resource":limiter,label+"_pct":100*floor/actual,
                       label+"_outputs_per_cycle":outputs/floor,label+"_service":r,
                       label+"_matrix_flops_per_cycle":work["VMAT"]/floor})
    require(0<result["ideal_cycles"]<=result["chip_cycles"]<=result["mapped_cycles"]<=actual,x["case"])
    return result


def rtl_rows(suite=SUITE):
    rows=[]
    cases=read(suite/"correlation/summary.json")["rows"]
    for entry in cases:
        if entry["cores"]!=16:
            continue
        path=suite/entry["case"]
        x=read(path/"summary.json")
        require(entry.get("latency")==STAGES and entry.get("matrix_writes",0)*MAC_PER_TILE==x["fma"]
                and "matrix_sha256" in x,"need current TensorCore RTL and correlation traces")
        check_identity(path,x)
        require(x["cycles"]==entry["cycles"] and x["status"]=="PASS" and sha(path/"issue.csv")==entry["trace_sha256"],
                "RTL evidence")
        a=account(path,x["cycles"])
        require(a==entry["critical"],"RTL ledger")
        # The synthetic 16-core fixture has M=N=64,K=32 (tile/check.py).
        case=entry["case"]
        if case.startswith("array-aot/"):
            shape=(64,64,48)
        elif case.startswith("early-store/tail/"):
            shape=(128,128,97)
        elif case in ("array16/fp16","array16/bf16"):
            shape=(64,64,32)
        else:
            require(case in ("array16/square128","array-search/winner","array-rerank/trial-00",
                             "array-rerank/trial-11","array-rerank/grid","early-store/square128/picked"),"unknown shape")
            shape=(128,128,128)
        m,n,k=shape
        useful=2*m*n*k
        require(x["fma"]==m*n*((k+15)//16*16),"K padding")
        serial=a["issue"]+a["loads"]+a["stores"]
        # Independent resource bounds. Matrix execution can overlap LSU.
        # 32 read edges per cold 512-byte block, 16 for a write. Count K padding
        # only in the executed-work indicator, never in useful mathematical FLOPs.
        arithmetic=useful/PEAK["VMAT"]
        cold_read=2*(m*k+n*k)/(16*16)
        cold_write=2*m*n/(16*32)
        service=max(arithmetic,cold_read,cold_write)
        require(service<=serial<=x["cycles"],"array limits")
        rows.append(dict(case=case,dtype=x["dtype"],m=m,n=n,k=k,rtl_edges=x["cycles"],
                        useful_flops_per_edge=useful/x["cycles"],array_peak=PEAK["VMAT"],
                        useful_pct=100*useful/x["cycles"]/PEAK["VMAT"],padded_pct=100*2*x["fma"]/x["cycles"]/PEAK["VMAT"],
                        ideal_flops_per_edge=useful/service,ideal_pct=100*service/x["cycles"],
                        compulsory_read=cold_read,compulsory_write=cold_write,compute=arithmetic,
                        critical_fixed=serial,critical_fixed_pct=100*serial/x["cycles"],**a))
    return rows


def save_csv(path,items):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=items[0])
        writer.writeheader()
        for item in items:
            writer.writerow({k:json.dumps(v,separators=(",",":")) if isinstance(v,(list,dict))
                             else round(v,8) if isinstance(v,float) else v for k,v in item.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--suite",type=Path,default=SUITE,help="current RTL qualification with correlation")
    args=parser.parse_args()
    rows=[]
    for sub in ("main","wide"):
        folder=args.evidence.resolve()/sub
        index=read(folder/"index.json")
        require(index["catalog"]==sha(OPERATORS/"release-2/catalog.json") and index["isa"]==sha(ISA_FILE)
                and index["library"]==sha(DEFAULT_LIB) and index["mesh"]==sha(DEFAULT_BINARY),"version mismatch")
        rows.extend(row(folder,x) for x in index["cases"])
    require(len({r["case"] for r in rows})==len(rows)==220,"missing schedule")
    mirrors={}
    for r in rows:
        if r["kind"]=="suite":
            continue
        key=r["name"],r["shape"]
        pair=mirrors.setdefault(key,{})
        pair[r["dtype"]]=(r["program"],r["cycles"])
    require(len(mirrors)==105 and all(p["fp16"]==p["bf16"] for p in mirrors.values()),"dtype results differ")
    require(len({r["name"] for r in rows})==37,"operator coverage")
    rtl=rtl_rows(args.suite)
    require(len(rtl)==12,"missing concurrent RTL evidence")
    dest=args.destination
    dest.mkdir(parents=True)
    save_csv(dest/"profile.csv",rows)
    save_csv(dest/"rtl.csv",rtl)
    write_json(dest/"profile.json",dict(status="PASS",measurement="UNMEASURED",grade="HYBRID_ESTIMATE",
               model=asdict(PROFILE),peak=PEAK,rows=rows,rtl=rtl,
               sources={("meshsim" if p==DEFAULT_BINARY else str(p.relative_to(ROOT))):sha(p) for p in (Path(__file__).resolve(),
                   ROOT/"tools/op_replay.py",ROOT/"npu/sim/replay.py",ROOT/"npu/tensor.py",ROOT/"npu/kernels.py",
                   OPERATORS/"release-2/catalog.json",ISA_FILE,DEFAULT_LIB,DEFAULT_BINARY)}))
    print(len(rows),"model rows,",len(rtl),"RTL rows")


if __name__=="__main__":
    main()
