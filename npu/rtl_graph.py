"""Run an actual AOT program through successive RTL launches, carrying RTL state."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from .execute import load_package
from .isa import ROOT,require,sha,write_json


def check(variant,out,exp=False):
    g,m,launches=load_package(variant/"aot")
    require(launches,"no launch")
    out.mkdir(parents=True)
    ref=variant/"result"
    # Build initial SPM independently. After launch 0 only RTL bytes feed RTL.
    ram=bytearray(m["placement"]["bytes"])
    for x,entry in zip(g["inputs"],m["inputs"]):
        name=x["name"]
        buf=m["placement"]["tensors"][name]
        source=variant/("aot" if x["kind"]=="constant" else "inputs")/entry["file"]
        b=source.read_bytes()
        require(len(b)==512*buf["blocks"],"shape mismatch")
        ram[512*buf["base"]:512*(buf["base"]+buf["blocks"])]=b
    image=out/"initial.bin"
    image.write_bytes(ram)
    evidence=[]
    for i,(entry,p) in enumerate(zip(m["launches"],launches)):
        require(sha(image)==sha(ref/f"k{i:03}.in"),"previous launch diverged")
        need_exp=any(w>>56==53 for c in p for w in c)
        require(not need_exp or exp,"VEXP requires opt-in experimental path")
        driver=ROOT/"integration"/("exp_check.py" if need_exp else "check.py")
        folder=out/f"k{i:03}"
        subprocess.run([sys.executable,driver,variant/"aot"/f"k{i:03}"/"program",image,
                        ref/f"k{i:03}.out",g["dtype"],folder],check=True)
        image=folder/"shared.bin"
        require(sha(image)==sha(ref/f"k{i:03}.out"),"mismatch at graph boundary")
        evidence.append(dict(op=entry["op"],sha256=sha(image),experimental_exp=need_exp))
    final=image.read_bytes()
    checks=[]
    for i,name in enumerate(g["outputs"]):
        buf=m["placement"]["tensors"][name]
        data=final[512*buf["base"]:512*(buf["base"]+buf["blocks"])]
        dest=out/f"output{i:03}.bin"
        dest.write_bytes(data)
        require(sha(dest)==sha(ref/dest.name),"output mismatch")
        checks.append(dict(name=name,sha256=sha(dest)))
    write_json(out/"summary.json",dict(status="PASS",dtype=g["dtype"],launches=evidence,outputs=checks,
               scope="sequential functional RTL reusing one core, all 16 ROMs, behavioral DMA/SPM"))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("variant",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--experimental-exp",action="store_true")
    args=ap.parse_args()
    check(args.variant,args.out,args.experimental_exp)
