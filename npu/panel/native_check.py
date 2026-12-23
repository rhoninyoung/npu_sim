"""Compile ordinary AOT packages, run one ROM in C++, Verilator and both P-Model APIs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess

import torch

from ..compiler import compile_export
from ..demo import put_inputs
from ..execute import execute, load_package
from ..isa import ABI, emit_programs, encode, require, sha, write_json
from ..kernels import Plan, generate, standalone
from ..oracle import make_image, judge, random_inputs, read_tensor, reference
from ..runtime import BUILD, Device
from ..oracle import DTYPES
from ..sim.replay import estimate, replay
from ..tensor import STAGES
from ..tile.aot import Gemm
from ..tile.cycles import simulate
from .check import CASES, match, sources
from .isa import collective
from .timing import CHECK_CYCLES, predict
from .protocol import images, malformed

CASES_NATIVE = dict(CASES, batch=(1152,384,128), transposed=(384,1152,128),
                     wrap=(512,512,32), fringe=(448,320,113), single=(64,64,1),
                    asymmetric=(128,576,128), cartesian=(256,256,128),
                    burst=(640,384,32), reverse=(384,320,47), skinny5=(320,256,49),
                    partial5=(576,320,33), last_group=(1024,1024,16),
                    ring5=(640,960,48), stripe=(256,384,32), fallback=(32,32,32))


def prepare(out,name,dt):
    m,n,k=CASES_NATIVE[name]
    task=standalone("mm",[(m,k),(k,n)])
    seed=2026 if dt=="fp16" else 8913
    xs=random_inputs(task,dt,seed)
    ep=torch.export.export(Gemm(),xs,strict=True)
    # No target, schedule selector, extra word or panel-mode flag.
    manifest=compile_export(ep,out/"aot")
    put_inputs(out/"inputs",manifest,xs)
    execute(out/"aot",out/"inputs",out/"host",keep=True)
    rom,=load_package(out/"aot")[2]
    native=collective(rom)
    require(native==(name!="fallback"),"default dispatch")
    # The normal AOT host clears its output arena. Re-run CLI and RTL
    # with the historical NaN canary in C to catch missing stores.
    src=out/"input.bin"
    image=make_image(task,xs,dt)
    end=task.output.base*512
    require(image[:end]==(out/"host/k000.in").read_bytes()[:end], "AOT input layout")
    src.write_bytes(image)
    program=out/"aot/k000/program"
    subprocess.run([BUILD/"npu-sim",dt,program,src,out/"cmodel"],check=True)
    golden=(out/"cmodel/shared.bin").read_bytes()
    require(golden==(out/"host/k000.out").read_bytes(),"CLI vs host")
    verdict=judge(read_tensor(golden,task.output,dt),reference(task,xs))
    if name=="cartesian":
        # This workload requests all four A_i B_j products. Compare each
        # quadrant bitwise with a separate 128^3 invocation.
        small=standalone("mm",[(128,128),(128,128)])
        ref=read_tensor(golden,task.output,dt)
        for i,a in enumerate(xs[0].chunk(2,dim=0)):
            for j,b in enumerate(xs[1].chunk(2,dim=1)):
                image=make_image(small,(a.contiguous(),b.contiguous()),dt)
                separate=Device().launch(generate(small),image,dt)
                got=read_tensor(separate,small.output,dt)
                require(torch.equal(got.view(torch.int16),
                                    ref[i*128:i*128+128,j*128:j*128+128].view(torch.int16)),
                        "Cartesian product differs from separate launch")
    # Independent original scalar ROM for small cases. Large cases are
    # checked against the legacy archive separately when it is supplied.
    if m*n*k<=384**3:
        old=generate(task,Plan(4,4,2,"row",True,4))
        require(Device().launch(old,bytearray(src.read_bytes()),dt)==golden,"scalar ROM drift")
    info=replay(program,out/"prediction",shared_blocks=task.blocks,
                compare_trace=[out/"cmodel/trace.csv"]) if native else None
    if native:
        require(info["cycles"]==manifest["predicted_rtl_edges"]==estimate(rom)["cycles"],
                "AOT prediction")
    write_json(out/"case.json",dict(shape=[m,n,k],dtype=dt,seed=seed,oracle=verdict,
               input=sha(src),output=sha(out/"cmodel/shared.bin"),
               admission=manifest["launches"][0]["admission"]))
    return rom,task.blocks


def verify(exe,out,rom,blocks,dt,pause,return_bytes=256):
    primary=return_bytes==256
    dest=out/(("stalled" if pause else "rtl")+("" if primary else "-half"))
    dest.mkdir()
    ticks=int(subprocess.check_output([exe,out/"aot/k000/program",out/"input.bin",
                                       dest,dt,str(pause)],text=True))
    require((dest/"result.bin").read_bytes()==(out/"cmodel/shared.bin").read_bytes(),
            f"{out} RTL image")
    native=collective(rom)
    if native:
        info,rows=predict(rom,blocks,pause,True,return_bytes=return_bytes)
        match(dest/"trace.csv",rows)
        if primary and not pause:
            match(out/"prediction/panel.csv",rows)
        timeline=[(t,z,pc) for pc,t in enumerate((CHECK_CYCLES,info["cycles"]-1)) for z in range(16)]
    else:
        info=dict(cycles=ticks)
    if primary and not pause:
        dispatched,clock=simulate(rom,16,blocks)
        reference=[(t,z,pc) for t,z,_,pc,_ in dispatched]
        require(clock["cycles"]==ticks,"clock-step mismatch")
        if native:
            require(reference==timeline,"collective dispatch")
        timeline=reference
    require(ticks==info["cycles"],"drain")
    with (dest/"issue.csv").open() as f:
        events=[(int(r["cycle"]),int(r["core"]),int(r["pc"]),int(r["word"],16))
                for r in csv.DictReader(f)]
    require(events==[(t,z,pc,rom[z][pc]) for t,z,pc in timeline],f"{dest} instruction drift")
    # Independent count of fully occupied clocks from the observed issues
    # and 16-bit retire mask, excluding frozen clocks.
    if native:
        inflight=full=0
        with (dest/"trace.csv").open() as f:
            for r in csv.DictReader(f):
                if int(r["step"]) and not int(r["blocked"]):
                    inflight+=(int(r["slot"])>=0)-(int(r["retire"])==65535)
                    full+=inflight==STAGES
        require(inflight==0 and full==info["full_pipeline"],"peak window")
    write_json(dest/"pass.json",info)
    print(out.name, dest.name, ticks,"PASS",flush=True)
    return dict(case=out.name,**info)


def cancellation(root,exe,dt,split=False):
    # Across three K blocks, (4096 + 1) - 4096 is exactly 1 in FP32.
    # Narrowing the partial sum before the last block would produce zero.
    # (2^24 + 1) - 2^24 rounds to zero in order. Reducing even and
    # odd K16 blocks independently would instead produce one.
    n,k=(128,128) if split else (320,48)
    task=standalone("mm",[(n,k),(k,n)])
    a=torch.zeros((n,k),dtype=DTYPES[dt])
    b=torch.ones((k,n),dtype=DTYPES[dt])
    a[:,0],a[:,16],a[:,32]=4096,1,-4096
    if split:
        b[0,:]=b[32,:]=4096
    out=root/(f"order-{dt}" if split else f"cancel-{dt}")
    out.mkdir()
    rom=generate(task)
    emit_programs(rom,out/"aot/k000/program")
    (out/"input.bin").write_bytes(make_image(task,(a,b),dt))
    subprocess.run([BUILD/"npu-sim",dt,out/"aot/k000/program",out/"input.bin",
                    out/"cmodel"],check=True)
    result=(out/"cmodel/shared.bin").read_bytes()
    require(bool((read_tensor(result,task.output,dt)==int(not split)).all()),"feedback rounding")
    return verify(exe,out,rom,task.blocks,dt,5)


def negative(root,exe):
    base=root/"short-fp16"
    src=base/"host/k000.in"
    prog=load_package(base/"aot")[2][0]
    attempts=[]
    for m,n,k in ((65,64,32),(64,65,32),(64,64,48),(1088,1024,64),(256,256,65535)):
        attempts.append([[encode("MMA.PANEL",m,n,k),encode("EXIT")] for _ in range(16)])
    for word in (encode("EXIT"), encode("MMA.PANEL",64,64,31)):
        attempts.append(prog[:15]+[[word,encode("EXIT")] if word>>56==216 else [word]])
    for i,p in enumerate(attempts):
        d=root/"reject"/str(i)
        emit_programs(p,d/"program")
        data=bytearray(src.read_bytes())
        from ..machine import verify as preflight
        for check in (lambda:preflight(p,len(data)//512),lambda:Device().launch(p,data,"fp16"),
                      lambda:predict(p,len(data)//512)):
            try:
                check()
            except (ValueError,RuntimeError):
                continue
            raise ValueError(f"accepted malformed program {i}")
        require(data==src.read_bytes(),"non-atomic rejection")
        require(subprocess.check_output([exe,d/"program",src,d,"fp16","-1"],
                text=True).strip()=="reject","RTL rejection")
    return len(attempts)


def main(root,archive=None):
    torch.set_num_threads(2)
    root.mkdir(parents=True)
    def fingerprint():
        return {**sources(),**{p:sha(p) for p in ("npu/sim/replay.py","npu/sim/meshsim.py",
                "npu/tile/aot.py","npu/panel/isa_check.cpp","npu/panel/native_check.py","npu/panel/protocol.py")}}
    before=fingerprint()
    subprocess.run(["bash","npu/panel/build_isa.sh",root/"obj"],check=True)
    exe=root/"obj/Vnpu_isa_array"
    subprocess.run(["bash","npu/panel/build_isa.sh",root/"obj-half","1"],check=True)
    half=root/"obj-half/Vnpu_isa_array"
    cases,stress,narrow,paired=[],[],[],0
    with ThreadPoolExecutor(6) as pool:
        for name in CASES_NATIVE:
            for dt in ("fp16","bf16"):
                out=root/f"{name}-{dt}"
                rom,blocks=prepare(out,name,dt)
                if archive and name in CASES:
                    old=archive/out.name
                    require(sha(old/"input.bin")==sha(out/"input.bin") and
                            sha(old/"compact/result.bin")==sha(out/"cmodel/shared.bin"), "old image")
                    paired+=1
                cases.append(pool.submit(verify,exe,out,rom,blocks,dt,0))
                if collective(rom):
                    narrow.append(pool.submit(verify,half,out,rom,blocks,dt,0,128))
                if name in ("tail","square256","odd","single","fringe","wrap","store_bound","burst","reverse"):
                    stress.append(pool.submit(verify,exe,out,rom,blocks,dt,7))
                    stress.append(pool.submit(verify,half,out,rom,blocks,dt,7,128))
                for job in cases+stress+narrow:
                    if job.done():
                        job.result()
        results=[job.result() for job in cases]
        pauses=[job.result() for job in stress]
        alternatives=[job.result() for job in narrow]
    exact=[cancellation(root,exe,dt,split) for dt in ("fp16","bf16") for split in (False,True)]
    rejected=negative(root,exe)+malformed(root/"malformed",exe)
    image_cases=images(root/"images",exe)
    require(before==fingerprint(),"source changed during test")
    for a,b in zip(results[::2],results[1::2]):
        require(a["cycles"]==b["cycles"],"dtype schedule")
        if a["case"].startswith(("rect-","square1024-")):
            require(a["full_pipeline"]==a["issues"]-STAGES+1,"bubbles in a full sweep")
        if a["case"].startswith("square1024-"):
            require(a["useful_pct"]>=95,"peak regression")
        if a["case"].startswith("square512-"):
            # 64 independent groups. The 32 ordered updates of one group
            # cannot complete earlier than 32*LAT. Include the final drain.
            require(a["longest_issue"]==64 and 32*STAGES<=a["cycles"]<=32*STAGES+160,
                    "dependency-limited sweep")
    for normal,thin in zip((r for r in results if "edge" in r),alternatives,strict=True):
        require(normal["case"]==thin["case"] and normal["cycles"]<=thin["cycles"] and
                normal["backpressure"]<=thin["backpressure"] and normal["issues"]==thin["issues"],"return sweep")
    for name,profile in (("profile.csv",results),("half.csv",alternatives)):
        with (root/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(profile[0]))
            writer.writeheader()
            writer.writerows(profile)
    summary=dict(status="PASS",abi=ABI,rom_cases=len(results),collectives=sum("edge" in x for x in results),
                 rejected=rejected,image_cases=image_cases,reset_pause=len(pauses),cancellation=len(exact),paired=paired,
                 narrow=len(alternatives),rtl_clocks=sum(x["cycles"] for x in results+pauses+exact+alternatives),
                 profile=sha(root/"profile.csv"),half_profile=sha(root/"half.csv"))
    write_json(root/"summary.json",dict(**summary,sources=before,rtl=sha(exe),half_rtl=sha(half)))
    print(root/"summary.json",summary)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--archive",type=Path,help="previous make panel verify directory")
    args=ap.parse_args()
    main(args.out,args.archive)
