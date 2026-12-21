"""Check accepted fused schedules against the single-instance control and data RTL."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from ..isa import ROOT,require,sha,write_json


def main(ops,out):
    out.mkdir(parents=True)
    def exercise(row):
        tag=row["path"]
        d=ops/tag/row["winner"]
        gate=json.loads((d/"gate.json").read_bytes())
        require(len(gate["roms"])==1 and gate["status"]=="PASS" and
                sha(d/"gate.json")==json.loads((d/"cost.json").read_bytes())["gate_sha256"],"gate")
        script="exp_check.py" if tag.startswith("mm_bias") else "check.py"
        dest=out/tag
        with (out/(tag+".log")).open("x") as log:
            subprocess.run([sys.executable,ROOT/"integration"/script,d/"k0",d/"k0.in",d/"k0.out",
                            gate["dtype"],dest],check=True,stdout=log,stderr=subprocess.STDOUT)
        proof=json.loads((dest/"summary.json").read_bytes())
        require(proof["status"]=="PASS" and sha(dest/"shared.bin")==sha(d/"k0.out")
                and sha(dest/"trace.csv")==sha(d/"sim0/trace.csv"),"RTL mismatch")
        print(tag,proof["issued"],flush=True)
        return dict(**row,issued=proof["issued"],image=sha(dest/"shared.bin"),trace=sha(dest/"trace.csv"))
    cases=json.loads((ops/"summary.json").read_bytes())["cases"]
    with ThreadPoolExecutor(3) as pool:
        proof=list(pool.map(exercise,cases))
    write_json(out/"summary.json",dict(status="PASS",cases=proof,scope="functional, single-instance reuse"))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ops",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    main(args.ops,args.output)
