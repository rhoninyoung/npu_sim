"""Recheck D8 hardware observations and isolate the effect of return bandwidth."""
import argparse
import csv
import json
from pathlib import Path

from ..isa import require, sha, load_programs, write_json
from ..oplab.gate import identity
from ..panel.model import Panel, PEAK
from ..tensor import K_TILE as STAGES  # archived standalone descriptor


def complete(arrivals, width):
    """FCFS service on 8 independent slices, one 1 KiB group per slice.

    Reuse the measured local arrivals, holding placement and issue order
    fixed. The direct 1024 B path bypasses the one-edge queue read.
    """
    free = 0
    for a in arrivals:
        free = max(free, a+int(width != 1024))+1024//width
    return free+2


def inspect(root, row):
    case, mode = row["case"], row["mode"]
    d = root/case/mode
    cmd = Panel.parse(int.from_bytes((d/"word.bin").read_bytes(),"little"))
    require(cmd.word == int(row["word"],16) and
            (mode != "compact" or cmd.fits_compact()), "descriptor")
    meta = json.loads((d.parent/"case.json").read_bytes())
    require(sha(d.parent/"input.bin") == meta["input"] and
            sha(d.parent/"golden.bin") == sha(d/"result.bin") == row["sha256"] == meta["golden"],
            "image drift")
    with (d/"trace.csv").open() as f:
        trace = list(csv.DictReader(f))
    arrivals, active, full, run, longest = [], 0, 0, 0, 0
    issued = set()
    for t, ev in enumerate(trace):
        require(int(ev["cycle"]) == t and int(ev["fire"]) == 1, "clock")
        if int(ev["dest"]) >= 0:
            arrivals.append(t)
        if int(ev["slot"]) >= 0:
            issued.add(t)
        require(int(ev["retire"]) == (65535 if t-STAGES in issued else 0), "retire")
        active += (t in issued)-(t-STAGES in issued)
        full += active == STAGES
        run = run+1 if t in issued else 0
        longest = max(longest,run)
    y,x,k = cmd.shape
    groups = y*x
    require(len(arrivals) == groups and len(issued) == groups*k and active == 0, "coverage")
    require(len(trace) == int(row["cycles"]) and arrivals[-1]+1 == int(row["local"])
            and full == int(row["full_pipeline"]) and longest == int(row["longest_issue"]),
            "cycle drift")
    sweep = {f"return_{w}":complete(arrivals,w) for w in (128,256,512,1024)}
    require(len(trace) == sweep["return_1024" if cmd.wide else "return_128"], "return drift")
    # First principles, in enabled clocks. No assumed initial fill or
    # free perfect overlap can reduce these separate work/dependency bounds.
    read = 4*max(cmd.r,cmd.c)*(groups//(cmd.r*cmd.c))*k
    chain = STAGES*k+groups
    math = groups*k+STAGES
    store = STAGES*k+(groups if cmd.wide else groups*8)
    lower = max(read,chain,math,store)
    require(len(trace) >= lower, "below work bound")
    ideal = cmd.m*cmd.n*cmd.k/PEAK
    # Repack scenario is conditional: distinct source/destination and
    # non-overlapping passes at 1 KiB/edge aggregate copy throughput.
    copy = (cmd.m+cmd.n)*16*k*2//1024 + cmd.m*cmd.n*2//1024
    return dict(case=case, mode=mode, cycles=len(trace), first_store=arrivals[0],
                full=full, longest=longest, math_lb=math, read_lb=read, feedback_lb=chain,
                return_lb=store, lower=lower, ceiling_pct=100*ideal/lower, **sweep,
                logical_copy_edges=copy, repack_ceiling_pct=100*ideal/(len(trace)+copy))


def audit(root, d7=None, prior=None):
    summary = json.loads((root/"summary.json").read_bytes())
    require(summary["status"] == "PASS" and summary["profile_sha256"] == sha(root/"profile.csv"),
            "profile integrity")
    with (root/"profile.csv").open() as f:
        data = [inspect(root,row) for row in csv.DictReader(f)]
    require(len(data) == summary["rtl"] == len({(r["case"],r["mode"]) for r in data}), "count")
    verified = {}
    for name in sorted({r["case"] for r in data}):
        here = root/name
        meta = json.loads((here/"case.json").read_bytes())
        require(identity(load_programs(here/"program")) == meta["rom"], "ROM drift")
        if d7 and (d7/name).is_dir():
            for item in ("input.bin","golden.bin"):
                require(sha(d7/name/item) == sha(here/item), f"D7 drift {name} {item}")
            verified[name] = meta["golden"]
    if d7:
        from ..experiments.gemm.inputs import SHAPES
        require(set(verified) == {f"{name}-{dt}" for name in SHAPES for dt in ("fp16","bf16")},
                "missing D7 pairs")
    if prior:
        for name in ("square128","tail"):
            here = root/"prior"/name
            require(load_programs(here/"program") == load_programs(prior/name/"program")
                    and sha(here/"input.bin") == sha(prior/name/"input.bin")
                    and sha(here/"golden.bin") == sha(prior/name/"shared.bin")
                    and sha(here/"ordinary.bin") == sha(here/"golden.bin")
                    and all(sha(here/m/"result.bin") == sha(here/"golden.bin")
                            for m in ("base","compact","wide")), f"prior {name}")
    with (root/"bounds.csv").open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    write_json(root/"audit.json", dict(status="PASS", profiles=len(data), d7=len(verified),
               prior=2 if prior else 0, bounds=sha(root/"bounds.csv"), script=sha(__file__)))
    print((root/"audit.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--d7",type=Path,help="optional existing D7 inputs folder")
    parser.add_argument("--prior",type=Path,help="optional existing K16 plan replay folder")
    args = parser.parse_args()
    audit(args.root,args.d7,args.prior)
