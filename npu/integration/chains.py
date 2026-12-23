"""Per-launch Q56 RTL checks for synthetic GEMM chains, attention and MLP."""
import argparse
from pathlib import Path
import subprocess
import torch
from ..compiler import compile_export
from ..demo import example, put_inputs, read_outputs
from ..execute import execute
from ..isa import emit_programs, require, sha, write_json
from ..kernels import Plan, generate, standalone
from ..oracle import DTYPES, judge, make_image, read_tensor, reference
from ..panel.isa import collective
from ..runtime import Device
from ..sim.replay import estimate


def rtl(exe,rom,src,d,dt,expected):
    d.mkdir()
    cycles=int(subprocess.check_output([exe,rom,src,d,dt,"0"]))
    output=d/"result.bin"
    require(output.read_bytes()==expected,f"{d} full Shared drift")
    return cycles,output


def chain(root,exe,dev,dt,variant,inputs):
    x,w1,w2=inputs
    launches=[]
    def run(op,*args):
        task=standalone(op,[tuple(t.shape) for t in args])
        use_panel=variant=="panel" and op=="mm"
        plan=Plan(collective=True) if use_panel else Plan(window=4,resident=True,stores=4)
        rom=generate(task,plan)
        task.check(rom)
        src=make_image(task,args,dt)
        gold=dev.launch(rom,src.copy(),dt)
        verdict=judge(read_tensor(gold,task.output,dt),reference(task,args))
        d=root/variant/str(len(launches))
        emit_programs(rom,d/"program")
        (d/"input.bin").write_bytes(src)
        cycles,result=rtl(exe,d/"program",d/"input.bin",d/"rtl",dt,gold)
        profile=estimate(rom)
        if collective(rom):
            require(profile["cycles"]==cycles,"collective clock drift")
        launches.append(dict(op=op,panel=collective(rom),rtl_cycles=cycles,
                             shared_traffic=profile["bytes"],numeric=verdict))
        return read_tensor(result.read_bytes(),task.output,dt)
    h=run("mm_relu",x,w1) if variant=="fused" else run("relu",run("mm",x,w1))
    result=run("mm",h,w2)
    # Two internal edges cross layout boundaries in the panel case.
    # Charge one read and one write per edge for an explicit copy.
    moved=4*h.numel()*h.element_size() if variant=="panel" else 0
    return result,dict(launches=launches,rtl_sum=sum(r["rtl_cycles"] for r in launches),
                       layout_copy_bytes_if_materialized=moved)


def graph(root,exe,name,dt):
    model,inputs=example(name,dt)
    with torch.no_grad():
        ref=model(*inputs)
        ep=torch.export.export(model,inputs,strict=True)
    package=root/"aot"
    manifest=compile_export(ep,package,attention=True)
    put_inputs(root/"inputs",manifest,inputs)
    launches=[]
    def check(i,program,previous,gold):
        tag=f"k{i:03}"
        # Only the first launch reads the host initializer. Every later
        # launch consumes the exact full image produced by the last DUT.
        src=root/"model"/"k000.in" if i==0 else root/f"k{i-1:03}"/"result.bin"
        require(src.read_bytes()==previous,"producer to consumer handoff")
        cycles,_=rtl(exe,package/tag/"program",src,root/tag,dt,gold)
        launches.append(dict(op=manifest["launches"][i]["op"],rtl_cycles=cycles,
                             panel=collective(program)))
    result=execute(package,root/"inputs",root/"model",keep=True,callback=check)
    require(result["exp_profile"]=="exp.q56.v1","profile")
    errors=[judge(x,y) for x,y in zip(read_outputs(root/"model"),ref,strict=True)]
    return dict(launches=launches,rtl_sum=sum(r["rtl_cycles"] for r in launches),
                dma_bytes=manifest["dma_bytes"],numeric=errors)


def main(out,exe):
    torch.set_num_threads(1)
    dev=Device()
    require(dev.exp_profile=="exp.q56.v1","set NPU_BUILD to the Q56 build")
    out.mkdir(parents=True)
    record=dict(exe=sha(exe),math=dev.exp_profile,host_cycles=None,ddr_bytes=None,
                layout_cycles=None,measurement="UNMEASURED",cases={})
    for dt in ("fp16","bf16"):
        rng=torch.Generator().manual_seed(93217)
        xs=[(torch.randn(64,64,generator=rng)/8).to(DTYPES[dt]) for _ in range(3)]
        cases=record["cases"][dt]={}
        baseline=None
        for kind in ("ordinary","panel","fused"):
            value,row=chain(out/dt,exe,dev,dt,kind,xs)
            if baseline is None:
                baseline=value
            require(torch.equal(value.view(torch.int16),baseline.view(torch.int16)),"chain bits")
            cases[kind]=row
            print(dt,kind,row["rtl_sum"],flush=True)
        for name in ("decode","block"):
            cases[name]=graph(out/dt/name,exe,name,dt)
            print(dt,name,cases[name]["rtl_sum"],flush=True)
    write_json(out/"summary.json",record)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("exe",type=Path)
    args=parser.parse_args()
    main(args.out,args.exe)
