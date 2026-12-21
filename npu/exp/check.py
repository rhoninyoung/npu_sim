#!/usr/bin/env python3
"""Differential verification of the approximate VEXP arithmetic candidate."""

import argparse
import collections
from decimal import Decimal, localcontext
import functools
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys

SRC=Path(__file__).resolve().parent
ROOT=SRC.parent.parent
sys.path.insert(0,str(ROOT))
from npu.float.check import PKG, compile_sim, fp32, run, simulate, tool
from npu.exp.coefficients import verify

RTL=[PKG,ROOT/"npu/vector/mesh16_vec_fp.sv",SRC/"mesh16_exp.sv",SRC/"mesh16_exp_lane.sv"]
QNAN=0x7fc00000
INF=0x7f800000
SEED=0x16e00


def value(raw):
    return struct.unpack("<f",struct.pack("<I",raw))[0]


def widen(mode,code):
    if mode==2:
        return code
    raw=code<<16 if mode else fp32(struct.unpack("<e",struct.pack("<H",code))[0])
    return QNAN if math.isnan(value(raw)) else raw


def narrow(mode,raw):
    if raw==QNAN:
        return 0x7fc0 if mode else 0x7e00
    if mode:
        return (raw+0x7fff+((raw>>16)&1))>>16
    try:
        return struct.unpack("<H",struct.pack("<e",value(raw)))[0]
    except OverflowError:
        return 0x7c00


@functools.lru_cache(maxsize=131072)
def reference(code):
    x=value(code)
    if math.isnan(x):
        return QNAN
    if x>=100:
        return INF
    if x<=-110:
        return 0
    if abs(x)<2**-28:
        return 0x3f800000
    # Direct RNE conversion of an 80-digit Decimal exp to the FP32 grid.
    with localcontext() as ctx:
        ctx.prec=80
        exact=Decimal.from_float(x).exp()
        k=max(-126,math.frexp(float(exact))[1]-1)
        if k>127:
            return INF
        mant=int((exact*Decimal(2)**(23-k)).to_integral_value())
        return ((k+126)<<23)+mant


def cases(count):
    rng=random.Random(SEED)
    for mode,group in enumerate(("fp16","bf16")):
        for code in range(65536):
            yield mode,code,group
    for _ in range(count):
        yield 2,rng.getrandbits(32),"fp32_bits"
        yield 2,fp32(rng.uniform(-110.,100.)),"fp32_range"
    special=[0,0x80000000,INF,0xff800000,QNAN,0xff800001,1,0x80000001]
    for code in special:
        yield 2,code,"fp32_edges"
    # All LUT boundaries in the exp output range, plus adjacent FP32 inputs.
    for i in range(-150*16,128*16+1):
        center=fp32(i*math.log(2)/16)
        for delta in (-1,0,1):
            if center+delta>=0:
                yield 2,center+delta,"fp32_edges"


def analyze(samples,rtl,host,out):
    groups=collections.defaultdict(collections.Counter)
    examples=[]
    with (out/"differences.csv").open("w") as f:
        print("group,x,rtl,decimal_rne,host_expf,fp16_rtl,bf16_rtl",file=f)
        for mode,code,group in samples:
            raw=widen(mode,code)
            x,got,h,b=(int(v,16) for v in next(rtl).split())
            if x!=raw:
                raise ValueError(f"widen failed {mode} {code:x}")
            target=reference(raw)
            lib=int(next(host),16)
            stats=groups[group]
            stats["cases"]+=1
            if got>INF and got!=QNAN:
                raise ValueError(f"invalid VEXP {raw:x} -> {got:x}")
            for label,expected in (("decimal",target),("host",lib)):
                diff=abs(got-expected)
                stats[label+"_differ"]+=int(diff!=0)
                if diff>stats[label+"_max_ulp"] or label+"_max_ulp" not in stats:
                    stats[label+"_max_ulp"]=diff
                for m,actual,name in ((0,h,"fp16"),(1,b,"bf16")):
                    stats[label+"_"+name+"_store_differ"]+=int(actual!=narrow(m,expected))
            if got!=target or got!=lib:
                print(f"{group},{raw:08x},{got:08x},{target:08x},{lib:08x},{h:04x},{b:04x}",file=f)
                if len(examples)<5:
                    examples.append(dict(x=f"{raw:08x}",rtl=f"{got:08x}",
                                         decimal=f"{target:08x}",host=f"{lib:08x}"))
    if next(rtl,None) is not None or next(host,None) is not None:
        raise ValueError("excess reference data")
    return dict(groups),examples


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--random-count",type=int,default=20000)
    args=parser.parse_args()
    if args.random_count<1:
        parser.error("random-count must be positive")
    out=args.output.resolve()
    out.mkdir(exist_ok=True,parents=True)
    summary=out/"summary.json"
    summary.write_text('{"status":"RUNNING"}\n')
    verify()
    run(out,[tool("verilator","verilator/5.054"),"--lint-only","-Wall",
             "--top-module","mesh16_exp_lane",*RTL],"lint.log")
    compile_sim(out,"exp_tb",RTL+[SRC/"exp_tb.sv"])
    run(out,["c++","-std=c++17","-O2","-fno-fast-math","-ffp-contract=off",
             SRC/"host.cpp","-o",out/"host"],"host_build.log")
    samples=list(cases(args.random_count))
    with (out/"input.txt").open("w") as f,(out/"host_input.txt").open("w") as h:
        for mode,code,_ in samples:
            print(mode,f"{code:08x}",file=f)
            print(f"{widen(mode,code):08x}",file=h)
    with (out/"host_input.txt").open() as h,(out/"host.txt").open("w") as f:
        subprocess.run([out/"host"],stdin=h,stdout=f,check=True)
    simulate(out,f"PASS VEXP={len(samples)}")
    with (out/"rtl.txt").open() as rtl,(out/"host.txt").open() as host:
        groups,examples=analyze(samples,rtl,host,out)
    sources=RTL+[SRC/f for f in ("check.py","exp_tb.sv","host.cpp","coefficients.py")]
    maxima={label:max(row[label+"_max_ulp"] for row in groups.values())
            for label in ("decimal","host")}
    stores=sum(row["decimal_"+kind+"_store_differ"] for row in groups.values()
               for kind in ("fp16","bf16"))
    ok=maxima["decimal"]==0 and maxima["host"]<=1 and stores==0
    result={"status":"PASS" if ok else "FAIL","scope":"VEXP candidate only, observed maxima on tested inputs",
            "count":len(samples),"seed":SEED,"observed_max_fp32_ulp":maxima,
            "reference":"Decimal exp 80 digits -> binary32 RNE; independently host std::exp(float)",
            "acceptance":"zero Decimal FP32 and narrowed differences, host <= 1 FP32 ULP on these samples",
            "groups":groups,"first_differences":examples,
            "source_sha256":{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                             for f in sources}}
    summary.write_text(json.dumps(result,indent=2)+"\n")
    print(summary.read_text())
    if not ok:
        raise SystemExit(1)


if __name__=="__main__":
    main()
