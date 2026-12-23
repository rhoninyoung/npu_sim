"""Enabled-cycle D8 port demand and an independently checked one-row RTL decode."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import subprocess

from ..isa import decode, emit_programs, require, sha, write_json
from ..kernels import Plan, generate, standalone
from ..oplab.gate import NumericGate
from ..oracle import make_image, judge, random_inputs, read_tensor, reference
from ..panel.timing import predict
from ..runtime import Device
from ..tensor import ACC_SLOTS, STAGES


def panel(out,m,n,k,width):
    task=standalone("mm",[(m,k),(k,n)])
    rom=generate(task)
    info,events=predict(rom,task.blocks,trace=True,return_bytes=width)
    ring=info["vlm_feedback"]>0
    stats=Counter()
    graph=out/f"{m}-{n}-{k}-{width}.csv"
    with graph.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("edge","shared_read_B","shared_write_B","operand_read_B_per_core",
                    "vlm_read_B_per_core","vlm_write_B_per_core","queue","blocked"))
        for t,_,a,b,g,clear,retire,dest,mask,_,level,blocked in events:
            # Non-final results use the bypass or one read-old ring slot.
            read=512*((a>=0)+(b>=0))
            write=width*mask.bit_count()
            operand=1024*int(g>=0)
            vr=1024*int(ring and g>=0 and not clear)
            vw=1024*int(ring and bool(retire) and dest<0)
            w.writerow((t,read,write,operand,vr,vw,level,blocked))
            stats["shared_read"]+=read
            stats["shared_write"]+=write
            stats["ring_rw_edges"]+=int(bool(vr and vw))
            stats["peak_read"]=max(stats["peak_read"],read)
            stats["peak_write"]=max(stats["peak_write"],write)
            stats["both"]+=int(bool(read and write))
    require(stats["shared_read"]==info["read_beats"]*128 and
            stats["shared_write"]==m*n*2 and stats["peak_read"]<=1024 and
            stats["peak_write"]==16*width and info["max_queue"]<=16,"invalid port count")
    return dict(m=m,n=n,k=k,shared_bytes=task.blocks*512,core_spm_bytes=0,
                reuse=info["issues"]*16*1024/stats["shared_read"],**stats,
                **{key:info[key] for key in ("cycles","return_bytes","backpressure","max_queue",
                                             "useful_pct","full_pipeline","vlm_feedback")})


def decode_case(d,exe,dt):
    task=standalone("mm",[(1,128),(128,128)])
    rom=generate(task,Plan(4,1,1,"row",True,4))
    proof=NumericGate(task,dt)(rom)
    emit_programs(rom,d/"program")
    xs=random_inputs(task,dt,37211)
    src=make_image(task,xs,dt)
    golden=Device().launch(rom,src.copy(),dt)
    judge(read_tensor(golden,task.output,dt),reference(task,xs))
    (d/"input.bin").write_bytes(src)
    ticks=int(subprocess.check_output([exe,d/"program",d/"input.bin",d,dt,"0"]))
    require((d/"result.bin").read_bytes()==golden,"decode bytes")
    with (d/"coverage.csv").open() as f:
        coverage={k:int(v) for k,v in next(csv.DictReader(f)).items()}
    with (d/"issue.csv").open() as f:
        rows=list(csv.DictReader(f))
    traffic=Counter()
    local=[set() for _ in range(16)]
    per_edge=Counter()
    for row in rows:
        z=int(row["core"])
        name,args=decode(int(row["word"],16))
        traffic[name]+=1
        if name in ("TDMA_LD","TDMA_ST","LDS","VST","STS"):
            local[z].add(args[1])
        if name in ("MMA.Z","MMA"):
            per_edge[int(row["cycle"])]+=1
    require(max(map(len,local))<=64 and sum(per_edge.values())==64,"decode shape")
    return dict(dtype=dt,cycles=ticks,proof=proof,traffic=dict(traffic),shared_bytes=len(src),
                max_local_blocks_touched=max(map(len,local)),peak_mma_cores=max(per_edge.values()),
                useful_pct=100*128*128/(65536*ticks),**coverage)


def run(out,exe):
    out.mkdir(parents=True)
    shapes=[(n,n,n) for n in (128,256,512,1024)]+[(640,960,48),(512,512,16)]
    predictions=[panel(out,*shape,width) for shape in shapes for width in (128,256)]
    decode_rows=[decode_case(out/dt,exe,dt) for dt in ("fp16","bf16")]
    write_json(out/"summary.json",dict(acc_dependency_limit=ACC_SLOTS/STAGES,
               d8_clock_model=predictions,decode_rtl=decode_rows,exe=sha(exe),
               scope="Port demand only. No SRAM timing, power or area estimate."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("exe",type=Path)
    args=parser.parse_args()
    run(args.out,args.exe)
