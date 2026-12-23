"""Exercise all opcodes on one concurrent Q56 array, with real mesh traffic."""
import argparse
import csv
import os
from pathlib import Path
import struct
import subprocess
from ..isa import ABI, OPS, decode, emit_programs, encode, fbits, require, sha, write_json
from ..machine import verify
from ..sim import replay
from ..runtime import Device, DEFAULT_LIB
from ..panel.protocol import images, malformed


def program(z):
    # Simultaneous reads of two shared inputs. Each core has a private
    # output range. Spill every vector result to make it observable.
    p = []
    def add(name,*args):
        p.append(encode(name,*args))
    for token in range(2):
        add("TDMA_LD",token,token,token)
    for token in range(2):
        add("WAIT",token)
        add("LDS",token,token)
    add("MMA.Z",0,0,1)
    add("VFIL",2,fbits((z+1)/32))
    add("LOOP",2,1)
    add("VADD",2,2,0)
    add("MMA",0,0,1)
    add("ACC2V",3,0)
    add("V2ACC",1,2)
    add("STS",1,2)
    add("TDMA_ST",0,2,2+20*z)
    add("VST",3,3)
    add("TDMA_ST",1,3,3+20*z)
    add("WAIT",0)
    add("WAIT",1)
    vectors=[("VADD",0,2),("VSUB",1,0),("VMUL",0,1),("VMAX",2,1),("VMIN",0,2),
             ("VEXP",2),("VRCP",2),("VRSQRT",2),("VTRANS",1),("VRSUM",0,13),
             ("VRMAX",1,11),("VFIL",fbits((z+3)/16)),("VROUND",3),
             ("VROW",1),("VCOL",0),("VZERO_TAIL",1,7)]
    for j,(op,*args) in enumerate(vectors):
        add(op,4,*args)
        add("VST",4,4)
        add("TDMA_ST",0,4,4+20*z+j)
        add("WAIT",0)
    add("EXIT")
    return p


def vector_timing(path,clock):
    # Each of the 16 vector opcodes has an immediately legal VST in
    # this region. Compare issue gaps, excluding unrelated DMA timing.
    previous={}
    observed=[{} for _ in range(16)]
    with path.open() as f:
        for r in csv.DictReader(f):
            core,cycle,word=int(r["core"]),int(r[clock]),int(r["word"],16)
            if decode(word)[0]=="VST" and core in previous:
                start,op=previous[core]
                if op>>60==3:
                    observed[core][decode(op)[0]]=cycle-start
            previous[core]=(cycle,word)
    require(len(observed[0])==16 and all(row==observed[0] for row in observed),
            "vector timing coverage or core mismatch")
    return observed[0]


def run(root,exe,fixed):
    root.mkdir(parents=True)
    model=Device(fixed/DEFAULT_LIB.name)
    require(model.exp_profile=="exp.q56.v1","Q56 C-Model required")
    rom=[program(z) for z in range(16)]
    blocks=322
    verify(rom,blocks)
    emit_programs(rom,root/"program")
    profile=replay.Profile()
    prepared,_=replay.prepare(rom,profile)
    with (root/"model.csv").open("w",newline="") as f, (root/"identity.csv").open("w",newline="") as ids:
        writer=csv.writer(f)
        writer.writerow(replay.TRACE.split(","))
        replay.schedule(prepared,profile,{},writer,csv.writer(ids))
    expected=vector_timing(root/"model.csv","issue")
    cases=[]
    covered=set()
    for dt in ("fp16","bf16"):
        d=root/dt
        d.mkdir()
        def scalar(x):
            return struct.pack("<e",x) if dt=="fp16" else struct.pack("<f",x)[2:]
        src=b"".join(scalar((1+(j*7)%23)/64) for j in range(512))+bytes([0xa5])*(320*512)
        (d/"input.bin").write_bytes(src)
        subprocess.run([fixed/"npu-sim",dt,root/"program",d/"input.bin",d/"ref"],check=True)
        ref=(d/"ref/shared.bin").read_bytes()
        require(model.launch(rom,bytearray(src),dt)==ref,"ABI/CLI mismatch")
        cycles=int(subprocess.check_output([exe,root/"program",d/"input.bin",d,dt,"-2"],text=True))
        require((d/"result.bin").read_bytes()==ref,dt+" Shared mismatch")
        def events(path):
            per_core=[[] for _ in range(16)]
            with path.open() as f:
                for row in csv.DictReader(f):
                    word=int(row["word"],16)
                    per_core[int(row["core"])].append((int(row["pc"]),word))
            return per_core
        trace=events(d/"issue.csv")
        require(trace==events(d/"ref/trace.csv"),"per-core ROM trace")
        for stream in trace:
            ops={decode(word)[0] for _,word in stream}
            require(ops==set(OPS)-{"MMA.PANEL"},"ordinary coverage")
            covered.update(ops)
        with (d/"coverage.csv").open() as f:
            coverage={k:int(v) for k,v in next(csv.DictReader(f)).items()}
        require(coverage["abort_tests"]==2 and coverage["bank_conflict"]>0 and
                coverage["mesh_stall"]>0,f"missing stress coverage {coverage}")
        gaps=vector_timing(d/"issue.csv","cycle")
        require(gaps==expected,f"vector timing mismatch {dt}: {gaps} vs {expected}")
        cases.append(dict(dtype=dt,cycles=cycles,issues=sum(map(len,trace)),
                          output=sha(d/"result.bin"),vector_issue_gaps=gaps,**coverage))
        print("PASS mixed",dt,cycles,flush=True)
    sizes=images(root/"images",exe,model)
    faults=malformed(root/"invalid",exe,model)
    covered.add("MMA.PANEL")
    require(covered==set(OPS),"opcode coverage")
    write_json(root/"summary.json",dict(abi=ABI,math=model.exp_profile,opcodes=sorted(covered),
          rtl=sha(exe),library=sha(fixed/DEFAULT_LIB.name),cases=cases,images=sizes,malformed=faults))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("exe",type=Path)
    parser.add_argument("--fixed",type=Path,default=os.environ.get("NPU_FIXED_BUILD","build-q56"))
    args=parser.parse_args()
    run(args.out,args.exe,args.fixed)
