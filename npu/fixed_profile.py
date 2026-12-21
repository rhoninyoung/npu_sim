"""Replay the exact package bytes under the independent Q56 exponential implementation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from .isa import ROOT,require,sha,write_json


def run(out,build):
    path=out/"fixed-profile"
    path.mkdir()
    rows=[]
    for folder in sorted((out/"graphs").glob("*-*")):
        result=json.loads((folder/"summary.json").read_text())
        var=result["winner"]
        variant=folder/var
        dest=path/folder.name
        subprocess.run([sys.executable,"-S","-m","npu.execute",variant/"aot",variant/"inputs",dest,"--keep-images"],
                       env=dict(os.environ,NPU_BUILD=str(build)),check=True,stdout=subprocess.PIPE)
        a=json.loads((dest/"result.json").read_text())
        b=json.loads((variant/"result/result.json").read_text())
        require(a["exp_profile"]=="exp.q56.v1" and b["exp_profile"]=="exp.host_float","profile selection")
        require(a["outputs"]==b["outputs"] and a["manifest_sha256"]==b["manifest_sha256"],"graph output mismatch")
        for i in range(a["launches"]):
            blob=f"k{i:03}.out"
            require(sha(dest/blob)==sha(variant/"result"/blob),"intermediate Shared difference")
        rows.append(dict(case=folder.name,variant=var,launches=a["launches"],outputs=a["outputs"]))
    require(len(rows)==6,"graph coverage")
    write_json(path/"summary.json",dict(status="PASS",compared_profiles=["exp.host_float","exp.q56.v1"],
               graphs=rows,launches=sum(r["launches"] for r in rows),
               scope="synthetic graph launch-boundary comparison, no general equivalence"))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--fixed-build",default=ROOT.parent/"build-q56",type=Path)
    args=ap.parse_args()
    run(args.out,args.fixed_build.resolve())
