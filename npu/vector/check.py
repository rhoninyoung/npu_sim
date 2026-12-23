#!/usr/bin/env python3
"""Generate independent FP32 tile expectations, cross-check CModel, simulate RTL."""

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent.parent
sys.path.insert(0, str(ROOT))
from npu.float.check import PKG, compile_sim, fp32, pack, run, simulate, tool
from npu.isa import ABI, OPS, encode
from npu.runtime import Device
from npu.vector.timing import execution_cycles

RTL = [PKG, SRC/"npu_vec_fp.sv", SRC/"npu_vec_sfu.sv", SRC/"npu_vec_alu.sv", SRC/"npu_vector.sv"]
CMODEL = ROOT/"npu/cmodel/model.cpp"
BINARY = ("VADD", "VSUB", "VMUL", "VMAX", "VMIN")
UNARY = ("VRCP", "VRSQRT", "VTRANS", "VROUND", "VROW", "VCOL")
MASKED = ("VRSUM", "VRMAX", "VZERO_TAIL")
ALL = BINARY+UNARY+MASKED+("VFIL",)
SEED = 0xF1632
SPECIAL = [0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x00800000,0x80800000,
           0x3f800000,0xbf800000,0x3f000000,0xbf000000,0x7f7fffff,0xff7fffff,
           0x7f800000,0xff800000,0x7f800001,0xffc54321,0x7fc00000,0x3f803000,
           0x3f818000,0x3f808000,0x3f801000,0x3f800001,0x33800000,0x33000000,
           0x47800000,0x477ff000,0x7f7f8000,0x00800001,0x80000003,0x80000005]
QNAN = 0x7fc00000


def value(raw):
    return struct.unpack("<f", struct.pack("<I",raw))[0]


def rounded(x):
    if math.isnan(x):
        return QNAN
    try:
        return fp32(x)
    except OverflowError:
        return 0xff800000 if x<0 else 0x7f800000


def narrow(bf, raw):
    x = value(raw)
    if math.isnan(x):
        return 0x7fc0 if bf else 0x7e00
    if bf:
        return (raw+0x7fff+((raw>>16)&1))>>16
    try:
        return struct.unpack("<H",struct.pack("<e",x))[0]
    except OverflowError:
        return 0xfc00 if x<0 else 0x7c00


def widen(bf, raw):
    if bf:
        return raw<<16
    return rounded(struct.unpack("<e", struct.pack("<H",raw))[0])


def binary(name, a, b):
    x,y = value(a),value(b)
    if name=="VADD":
        return rounded(x+y)
    if name=="VSUB":
        return rounded(x-y)
    if name=="VMUL":
        return rounded(x*y)
    if math.isnan(x) or math.isnan(y):
        return QNAN
    if x==0 and y==0:
        return (a & b) if name=="VMAX" else (a | b)
    if name=="VMAX":
        return a if x>y else b
    if name=="VMIN":
        return a if x<y else b
    raise ValueError(name)


def inverse(raw, sqrt_first):
    x = value(raw)
    if x==0:
        return (raw&0x80000000) | 0x7f800000
    if sqrt_first:
        if x<0:
            return QNAN
        x=value(rounded(math.sqrt(x)))
    return rounded(1.0/x)


def reference(name, bf, a, b, arg):
    if name in ("VRCP", "VRSQRT"):
        return [inverse(x,name=="VRSQRT") for x in a]
    if name in BINARY:
        return [binary(name,x,y) for x,y in zip(a,b)]
    if name=="VTRANS":
        return [a[16*(i%16)+i//16] for i in range(256)]
    if name=="VROW":
        return a[:16]*16
    if name=="VCOL":
        return [a[i//16*16] for i in range(256)]
    if name=="VFIL":
        return [arg]*256
    if name=="VROUND":
        return [widen(bf,narrow(bf,x)) for x in a]
    if name=="VZERO_TAIL":
        return [x if i%16<arg else 0 for i,x in enumerate(a)]
    if name not in ("VRSUM","VRMAX"):
        raise ValueError(name)
    result = []
    for base in range(0,256,16):
        acc = 0 if name=="VRSUM" else 0xff800000
        for item in a[base:base+arg]:
            acc = binary("VADD" if name=="VRSUM" else "VMAX",acc,item)
        result.extend([acc]*16)
    return result


def instruction(name, arg, dst=0):
    if name in BINARY:
        return encode(name,dst,0,1)
    if name=="VFIL":
        return encode(name,dst,arg)
    if name in MASKED:
        return encode(name,dst,0,arg)
    return encode(name,dst,0)


def model_samples(out, rng):
    # Build the actual C ABI directly so there is no dependency on an earlier
    # CMake build or a stale library. Keep all outputs in the requested folder.
    lib = out/("test_model.dylib" if sys.platform=="darwin" else "test_model.so")
    run(out,["c++","-std=c++17","-O2","-fno-fast-math","-ffp-contract=off",
             "-fPIC","-shared",CMODEL,"-o",lib],"cmodel_build.log")
    device = Device(lib)
    for bf in (0,1):
        dtype = "bf16" if bf else "fp16"
        program, rows = [], []
        memory = bytearray()
        for name in ALL:
            for arg in ((1,5,15,16) if name in MASKED else (0x3f807fff,)):
                src = []
                for _ in range(2):
                    raw = [narrow(bf,fp32(rng.uniform(-10.,10.))) for _ in range(256)]
                    raw[:16] = [narrow(bf,x) for x in SPECIAL[:16]]
                    src.append([widen(bf,x) for x in raw])
                    memory.extend(struct.pack("<256H",*raw))
                idx = len(memory)//512
                memory.extend(b"\x00\x7e"*256)
                word = instruction(name,arg)
                program.extend([encode("TDMA_LD",0,0,idx-2),encode("TDMA_LD",1,1,idx-1),
                                encode("WAIT",0),encode("WAIT",1),encode("LDS",0,0),
                                encode("LDS",1,1),word,encode("VST",0,2),
                                encode("TDMA_ST",0,2,idx),encode("WAIT",0)])
                rows.append((name,bf,*src,arg,word,idx))
        program.append(encode("EXIT"))
        (out/f"{dtype}.bin").write_bytes(struct.pack(f"<{len(program)}Q",*program))
        (out/f"{dtype}.input").write_bytes(memory)
        device.launch([program]+[[encode("EXIT")] for _ in range(15)],memory,dtype)
        (out/f"{dtype}.shared").write_bytes(memory)
        for name,mode,a,b,arg,word,idx in rows:
            codes = list(struct.unpack_from("<256H",memory,512*idx))
            ref_codes = [narrow(mode,x) for x in reference(name,mode,a,b,arg)]
            if codes!=ref_codes:
                raise RuntimeError(f"{name} {dtype} CModel VST mismatch")
            yield name,mode,a,b,arg,word,codes


def tests(out, rng, repeat):
    yield from model_samples(out,rng)
    for bf in (0,1):
        for name in ALL:
            cases = range(1,17) if name in MASKED else range(4)
            for k in cases:
                a = [SPECIAL[(i//16+16*(k%2))%32] for i in range(256)]
                b = [SPECIAL[(i%16+16*((k//2)%2))%32] for i in range(256)]
                if name not in BINARY:
                    a = [SPECIAL[i%32] for i in range(256)]
                    # Lexical (+2^30 + 1) + -2^30 must be +0.
                    a[:16] = [fp32(2**30),fp32(1),fp32(-2**30)]+[0]*13
                    # Tails with NaNs must be skipped for prefixes.
                    a[16:32] = [0x80000000]*k + [QNAN]*(16-k)
                    a[32:48] = [0x80000000]*16
                arg = [0x80000000,0x7f800001,0xff823456,0x3f808000][k] if name=="VFIL" else k
                yield name,bf,a,b,arg,instruction(name,arg,15),None
            for t in range(repeat):
                a = [rng.getrandbits(32) for _ in range(256)]
                b = [rng.getrandbits(32) for _ in range(256)]
                if t%3==0:
                    b = [((x^0x80000000)+rng.randrange(-1,2))&0xffffffff for x in a]
                if t%3==1:
                    b = [x&0xff800000 | (y&0x7fffff) for x,y in zip(a,b)]
                arg = rng.getrandbits(32) if name=="VFIL" else rng.randrange(1,17)
                yield name,bf,a,b,arg,instruction(name,arg,rng.randrange(16)),None
    bad_words = [encode("VEXP",0,0), encode("VRCP",0,0)|1, encode("VRSQRT",0,0)|(1<<32)]
    bad_words += [encode("EXIT"),encode("MMA.Z",0,0,1),0,2**64-1,
                  encode("VMUL",0,0,1)|1,encode("VADD",0,0,1)|(16<<48),
                  encode("VFIL",0,0)|(1<<32),encode("VROUND",0,0)|(16<<40)]
    bad_words += [(OPS[op][0]<<56)|(invalid<<32) for op in MASKED for invalid in (0,17,33,255)]
    for word in bad_words:
        yield "REJECT",0,[0]*256,[0]*256,0,word,None


def check_sfu(out):
    out.mkdir(exist_ok=True)
    oracle=out/"oracle"
    run(out,["c++","-std=c++17","-O2","-Wall","-Wextra","-Werror",
             "-fno-fast-math","-ffp-contract=off",SRC/"sfu_oracle.cpp","-o",oracle],
        "oracle_build.log")
    with (out/"sfu.txt").open("w") as f:
        subprocess.run([oracle],stdout=f,check=True)
    count=2*65536+256*9*2+20000
    compile_sim(out,"sfu_tb",RTL[:3]+[SRC/"sfu_tb.sv"])
    simulate(out,f"PASS sfu={count}")
    return {"cases":count,"seed":0x16fa32,"checked":["1/x","sqrtf(x)","1/sqrtf(x)"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--random-per-op",type=int,default=8)
    args=parser.parse_args()
    if args.random_per_op<0:
        parser.error("negative test count")
    rng = random.Random(SEED)
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    summary=out/"summary.json"
    summary.write_text('{"status":"RUNNING"}\n')
    run(out,[tool("verilator","verilator/5.054"),"--lint-only","-Wall",
             "--top-module","npu_vector",*RTL],"lint.log")
    compile_sim(out,"vector_tb",[*RTL,SRC/"vector_tb.sv"])
    counts=collections.Counter()
    requests=checked=stalled=0
    cycles=10  # initial reset, two reset-flush tests, final drain
    with (out/"vector.txt").open("w") as stim:
        for name,bf,a,b,arg,word,codes in tests(out,rng,args.random_per_op):
            illegal=name=="REJECT"
            expected=[0]*256 if illegal else reference(name,bf,a,b,arg)
            latency=0 if illegal else execution_cycles(name,arg)
            stalls=rng.randrange(4)
            print(f"{word:016x}",bf,pack(a),pack(b),pack(expected),int(illegal),
                  latency,stalls,int(codes is not None),pack(codes,4) if codes else "0",file=stim)
            counts[name]+=1
            requests+=1
            cycles+=1+latency+stalls
            stalled+=stalls
            checked+=int(codes is not None)
    simulate(out,f"PASS vectors={requests} cycles={cycles}")
    negative=out/"negative"
    negative.mkdir(exist_ok=True)
    with (out/"vector.txt").open() as f:
        fields=f.readline().split()
    fields[4]=f"{int(fields[4],16)^1:x}"
    (negative/"vector.txt").write_text(" ".join(fields)+"\n")
    (negative/"run.vvp").write_bytes((out/"run.vvp").read_bytes())
    simulate(negative,"result mismatch case=0 lane=0",negative=True)
    sfu=check_sfu(out/"sfu")
    sources=RTL+[SRC/"timing.py",SRC/"vector_tb.sv",SRC/"sfu_oracle.cpp",SRC/"sfu_tb.sv",Path(__file__),CMODEL,CMODEL.with_name("numeric.hpp"),
                 ROOT/"npu/spec/isa.json",ROOT/"npu/float/check.py"]
    result={"status":"PASS","abi":ABI,"scope":"standalone vector tile, 16 FP32 lanes",
            "simulation":"Icarus","lint":"Verilator -Wall",
            "unimplemented_sfu":["VEXP"],"sfu":sfu,
            "ops":dict(counts),"seed":SEED,"requests":requests,"cycles":cycles,
            "output_stall_cycles":stalled,"checked_fp32_lanes":256*(requests-counts["REJECT"]),
            "cmodel_vst_tiles":checked,"cmodel_vst_lanes":256*checked,
            "negative_expected_bitflip_detected":True,
            "source_sha256":{str(p.resolve().relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sources}}
    summary.write_text(json.dumps(result,indent=2)+"\n")
    print(summary.read_text())


if __name__=="__main__":
    main()
