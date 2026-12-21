"""Standalone 16-core functional RTL test, stdlib only. Run in the prepared package."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def output(path):
    return [int(s,16) for s in path.read_text().splitlines() if s.strip() and not s.strip().startswith("//")]


def events(path):
    with path.open() as f:
        return [tuple(int(row[k],16 if k=="word" else 10) for k in ("cycle","core","seq","pc","word"))
                for row in csv.DictReader(f)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--check-existing",type=Path,help="validate existing Icarus logs without invoking VCS")
    args=p.parse_args()
    base=Path(__file__).resolve().parent
    plan=json.loads((base/"cases.json").read_bytes())
    for f,h in plan["files"].items():
        check(sha(base/f)==h,"input changed: "+f)
    out=args.out.resolve()
    if args.check_existing is None and not shutil.which("vcs"):
        raise SystemExit("VCS unavailable. No simulation run.")
    out.mkdir(parents=True)
    if args.check_existing is None:
        subprocess.run(["vcs","-full64","-sverilog","-top","array_tb","-o","simv",
                        *(base/s for s in plan["sources"])],cwd=out,check=True,
                       stdout=(out/"compile.log").open("w"),stderr=subprocess.STDOUT)
    for label,case in plan["cases"].items():
        src=base/label
        if args.check_existing is not None:
            actual=args.check_existing/case["evidence"]
        else:
            actual=out/label
            actual.mkdir()
            for name in ("sizes.hex","rom.hex","shared.hex"):
                shutil.copyfile(src/name,actual/name)
            with (actual/"sim.log").open("w") as log:
                subprocess.run([out/"simv",f'+BF={case["bf"]}',f'+BLOCKS={case["blocks"]}'],
                               stdout=log,stderr=subprocess.STDOUT,cwd=actual,check=True)
        check(output(actual/"out.hex")==output(src/"golden.hex"),label+" memory")
        check(events(actual/"issue.csv")==events(src/"reference.csv"),label+" per-core edges")
        marker=re.search(r"ARRAY_PASS (.*)",(actual/"sim.log").read_text())
        fields=re.findall(r"(\w+)=(\d+)",marker[1]) if marker else []
        check(len(fields)==len(case["metrics"]) and {k:int(v) for k,v in fields}==case["metrics"],
              label+" accounting")
    status=dict(status="PASS",simulator="ICARUS_LOG_CHECK_ONLY" if args.check_existing else "VCS",
                cases=list(plan["cases"]),scope="NPU concurrent GEMM only")
    (out/"summary.json").write_text(json.dumps(status,indent=2)+"\n")
    print(status)


if __name__=="__main__":
    main()
