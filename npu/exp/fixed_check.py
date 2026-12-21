#!/usr/bin/env python3
"""Replay VEXP against the C++17 fixed arithmetic profile, no cached results."""

import argparse
import collections
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent.parent
sys.path.insert(0,str(ROOT))
from npu.exp.check import RTL, SEED, cases, narrow, widen
from npu.exp.coefficients import verify
from npu.float.check import compile_sim, run, simulate

CHALLENGES = {0x39b4a000:0x3f800b4a, 0xbe9fe000:0x3f3b56de}


def compare(samples, rtl, model):
    counts=collections.Counter()
    cases_seen={}
    for i,(sample,hw,sw) in enumerate(itertools.zip_longest(samples,rtl,model)):
        if sample is None or hw is None or sw is None:
            raise ValueError(f"trace length at {i}")
        mode,code,group=sample
        raw=widen(mode,code)
        x,y,half,bfloat=(int(v,16) for v in hw.split())
        a,b=(int(v,16) for v in sw.split())
        if a!=raw or x!=raw:
            raise ValueError(f"input mismatch at {i}")
        if b!=y:
            raise ValueError(f"FP32 mismatch at {i} x={raw:08x} rtl={y:08x} fixed={b:08x}")
        if half!=narrow(0,b) or bfloat!=narrow(1,b):
            raise ValueError(f"narrow mismatch at {i} x={raw:08x}")
        if raw in CHALLENGES:
            if b!=CHALLENGES[raw]:
                raise ValueError(f"cancellation witness drift x={raw:08x}")
            cases_seen[f"{raw:08x}"]=f"{b:08x}"
        counts[group]+=1
    return dict(counts),cases_seen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--random-count",type=int,default=20000)
    args=parser.parse_args()
    if args.random_count<1:
        parser.error("random-count must be positive")
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    summary=out/"summary.json"
    summary.write_text('{"status":"RUNNING"}\n')
    verify()
    compile_sim(out,"exp_tb",RTL+[SRC/"exp_tb.sv"])
    run(out,["c++","-std=c++17","-O2","-Wall","-Wextra","-Wpedantic","-Werror",
             "-fno-fast-math","-ffp-contract=off",SRC/"fixed_driver.cpp","-o",out/"fixed"],
        "fixed_build.log")
    samples=list(cases(args.random_count))
    with (out/"input.txt").open("w") as stim,(out/"fixed_input.txt").open("w") as fp:
        for mode,code,_ in samples:
            print(mode,f"{code:08x}",file=stim)
            print(f"{widen(mode,code):08x}",file=fp)
    # Run the executable on source-generated inputs independently of the RTL.
    with (out/"fixed_input.txt").open() as fp,(out/"fixed.txt").open("w") as result:
        subprocess.run([out/"fixed"],stdin=fp,stdout=result,check=True)
    simulate(out,f"PASS VEXP={len(samples)}")
    with (out/"rtl.txt").open() as hw,(out/"fixed.txt").open() as sw:
        counts,witnesses=compare(samples,hw,sw)
    if len(witnesses)!=len(CHALLENGES):
        raise ValueError("missing cancellation probes")
    # A one-bit FP32 error should fail even when both narrow stores still match.
    try:
        compare([(2,0,"negative")],["00000000 3f800000 3c00 3f80"],["00000000 3f800001"])
    except ValueError as exc:
        if not str(exc).startswith("FP32 mismatch"):
            raise
        (out/"negative.log").write_text(str(exc)+"\n")
    else:
        raise RuntimeError("one-bit mismatch missed")
    sources=RTL+[SRC/f for f in ("fixed.hpp","fixed_driver.cpp","fixed_check.py",
                                "check.py","exp_tb.sv","coefficients.py")]
    result={"status":"PASS","scope":"C++17 integer VEXP profile vs simulated RTL, scalar only",
            "simulation":"Icarus","seed":SEED,"count":len(samples),"groups":counts,
            "fp32_differences":0,"fp16_store_differences":0,"bf16_store_differences":0,
            "cancellation_witnesses":witnesses,"negative_bitflip_detected":True,
            "source_sha256":{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                             for f in sources},
            "trace_sha256":{f:hashlib.sha256((out/f).read_bytes()).hexdigest()
                            for f in ("input.txt","fixed_input.txt","fixed.txt","rtl.txt")}}
    summary.write_text(json.dumps(result,indent=2)+"\n")
    print(summary.read_text())


if __name__=="__main__":
    main()
