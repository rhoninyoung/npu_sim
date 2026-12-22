"""Functional RTL integration of up to sixteen physical GEMM cores and a shared Mesh."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import random
import re
import struct
import subprocess
import sys

HERE=Path(__file__).resolve().parent
NPU=HERE.parent
sys.path.insert(0,str(NPU.parent))
from npu.fabric.cluster import physical,parse_hex
from npu.isa import ROOT,decode,emit_programs,expand,load_programs,require,sha,write_json
from npu.kernels import standalone,generate,Plan
from npu.runtime import Device
from npu.tensor import K_TILE, MMA_II, MAC_PER_TILE
from npu.machine import verify

RTL=[NPU/"float/npu_fp.sv",NPU/"float/npu_fp_tile.sv",NPU/"rtl/npu_decode.sv",
     NPU/"rtl/npu_core_ctrl.sv",*sorted((NPU/"fabric").glob("npu_*.sv")),*sorted(HERE.glob("npu_*.sv"))]


def invoke(command,out,log,timeout=600):
    with (out/log).open("w") as f:
        job=subprocess.run(command,cwd=out,text=True,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    result=(out/log).read_text()
    require(job.returncode==0,f"{log}: {result[-1000:]}")
    return result


def compile_top(out,count,lint=True,*,compiled=False):
    if lint:
        invoke(["verilator","--lint-only","-Wall","--top-module","npu_array",f"-GCORES={count}",*RTL],out,"lint.log")
    if compiled:
        # The peak test exercises millions of registered FMA operations.
        # Compile exactly the same SV harness, including the passive FP32 taps.
        obj=out/"obj"
        invoke(["verilator","--binary","--timing","--unroll-count","1","-j","2",
                "--Mdir",obj,"--top-module","array_tb",f"-GCORES={count}",
                *RTL,HERE/"array_tb.sv"],out,"build.log")
        return obj/"Varray_tb"
    binary=out/"array.vvp"
    invoke(["iverilog","-g2012","-s","array_tb","-P",f"array_tb.CORES={count}",
            "-o",binary,*RTL,HERE/"array_tb.sv"],out,"build.log")
    return binary


def synthetic(dtype,cores):
    rng=random.Random(312877)
    m,k,n=(32,48,32) if cores==1 else (64,32,64)
    task=standalone("mm",[(m,k),(k,n)])
    programs=generate(task,Plan(4,2,2,stores=4) if cores==1 else Plan(4,stores=4))
    task.check(programs)
    a=[[rng.randrange(-2,3) for _ in range(k)] for _ in range(m)]
    b=[[rng.randrange(-2,3) for _ in range(n)] for _ in range(k)]
    c=[[sum(x*y for x,y in zip(r,col)) for col in zip(*b)] for r in a]
    def enc(v):
        return struct.pack("<e",v) if dtype=="fp16" else struct.pack("<f",v)[2:]
    def tiles(x):
        return b"".join(enc(x[i+r][j+h]) for i in range(0,len(x),16) for j in range(0,len(x[0]),16)
                        for r in range(16) for h in range(16))
    inputs=tiles(a)+tiles(b)
    oracle=inputs+tiles(c)
    return programs,inputs+b"\xad\xde"*(m*n),oracle


def run(out,binary,cores,dtype,prog,image,oracle):
    out.mkdir()
    emit_programs(prog,out/"program")
    blocks=len(image)//512
    require(1<=blocks<=512 and all(len(p)<=256 for p in prog) and
            all(len(p)==1 for p in prog[cores:]),"simulation capacity")
    verify(prog,blocks)
    expected=Device().launch(prog,bytearray(image),dtype)
    require(expected==oracle,"C model or math oracle mismatch")
    (out/"input.bin").write_bytes(image)
    (out/"expected.bin").write_bytes(expected)
    (out/"rom.hex").write_text("".join(f"{w:016x}\n" for p in prog[:cores] for w in p+[0]*(256-len(p))))
    (out/"sizes.hex").write_text("".join(f"{len(p):05x}\n" for p in prog[:cores]))
    init=image+b"\xbc"*(512*512-len(image))
    order=sorted(range(512),key=physical)
    (out/"shared.hex").write_text("".join(init[k:k+128][::-1].hex()+"\n" for b in order for k in range(b*512,b*512+512,128)))
    runner=["vvp",binary] if binary.suffix==".vvp" else [binary]
    log=invoke([*runner,f"+BLOCKS={blocks}",f"+BF={int(dtype=='bf16')}"],out,"sim.log",timeout=1800)
    match=re.search(r"ARRAY_PASS (.*)",log)
    require(match,log[-1200:])
    result={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",match[1])}
    dynamic=[list(expand(p)) for p in prog[:cores]]
    observed=[0]*cores
    counts=Counter()
    with (out/"issue.csv").open() as stream:
        for row in csv.DictReader(stream):
            c,seq,pc=map(int,(row["core"],row["seq"],row["pc"]))
            require(0<=c<cores and seq==observed[c] and pc==dynamic[c][seq] and
                    prog[c][pc]==int(row["word"],16),"RTL diverged from program")
            counts[decode(prog[c][pc])[0]]+=1
            observed[c]+=1
    require(observed==list(map(len,dynamic)) and sum(observed)==result["issued"],"truncated execution")
    ld,st=counts["TDMA_LD"],counts["TDMA_ST"]
    require((result["req"],result["ack"],result["data"])==(ld,st,(ld+st)*4),"wrong Mesh count")
    require((result["lsu"],result["scatter"],result["gather"])==
            ((counts["LDS"]+counts["STS"])*16,ld*16,st*16),"wrong SPM count")
    require(result["peak_issue"]==cores,"did not see simultaneous issue")
    raw=parse_hex(out/"out.hex")
    actual=b"".join(raw[physical(i)*512:physical(i)*512+512] for i in range(512))
    (out/"shared.bin").write_bytes(actual[:len(image)])
    require(actual==expected+init[len(image):],"RTL Shared mismatch")
    result.update(status="PASS",cores=cores,dtype=dtype,op_counts=dict(counts),
                  fma=(counts["MMA.Z"]+counts["MMA"])*MAC_PER_TILE,
                  input_sha256=sha(out/"input.bin"),shared_sha256=sha(out/"shared.bin"),
                  matrix_sha256=sha(out/"matrix.csv"),
                  checked_bytes=len(actual),program_sha256=[sha(out/"program"/f"c{i:02}.bin") for i in range(16)])
    write_json(out/"summary.json",result)
    print(out.name,result["cores"],result["issued"],result["cycles"],flush=True)
    return result


def main(args):
    out=args.output.resolve()
    out.mkdir(parents=True)
    cores=args.cores
    binary=compile_top(out,cores,lint=(cores==1))
    reports=[run(out/b,binary,cores,b,*synthetic(b,cores)) for b in ("fp16","bf16")]
    if args.square128:
        require(cores==16,"128³ ROMs require all sixteen cores")
        trial=args.square128.resolve()
        reports.append(run(out/"square128",binary,cores,"fp16",load_programs(trial/"program"),
                           (trial/"input.bin").read_bytes(),(trial/"cmodel/shared.bin").read_bytes()))
    write_json(out/"summary.json",dict(status="PASS",scope="RTL GEMM path, synchronous clock, simulation memories",
               local_block_capacity=64,shared_block_capacity=512,k_parallel=K_TILE,mma_ii=MMA_II,cores=cores,
               lint_this_instance=(cores==1),rtl_sha256={f.name:sha(f) for f in RTL+[HERE/"array_tb.sv"]},cases=reports))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("--cores",type=int,choices=[1,16],default=1)
    ap.add_argument("--square128",type=Path)
    main(ap.parse_args())
