"""Reconstruct native C-link data transitions from verified output and RTL order."""
import argparse
import csv
import json
from pathlib import Path

from ..isa import require, sha, write_json
from .asap7 import PVT

VOLTAGE=PVT["TT"][0]


def activity(case,rtl):
    spec=json.loads((case/"case.json").read_text())
    info=json.loads((rtl/"pass.json").read_text())
    m,n,_=spec["shape"]
    image=rtl/"result.bin"
    require(sha(image)==spec["output"],"unverified RTL output")
    data=image.read_bytes()[-2*m*n:]
    width=info["return_bytes"]
    last=[0]*16
    changes=sent=0
    seen=set()
    with (rtl/"trace.csv").open() as f:
        for row in csv.DictReader(f):
            if not int(row["mask"]):
                continue
            address=int(row["addr"])
            require(int(row["mask"])==65535 and address not in seen,"return skew")
            seen.add(address)
            group,offset=divmod(address,4)
            i,j=divmod(group,n//64)
            for core in range(16):
                tile=(4*i+core//4)*(n//16)+4*j+core%4
                begin=512*tile+128*offset
                end=begin+width
                require(0<=begin<end<=len(data) and offset*128+width<=512,"tile")
                value=int.from_bytes(data[begin:end],"little")
                changes+=(last[core]^value).bit_count()
                last[core]=value
                sent+=width
    require(sent==2*m*n,"traffic")
    # Two registered hops each see the same transitions, assuming a
    # zero initial bus and idle hold. Evaluate one illustrative C,V,f point.
    joules=2*changes*0.5*200e-15*VOLTAGE**2
    return dict(case=case.name,bytes_per_core=width,clocks=info["cycles"],
                queue=info["max_queue"],backpressure=info["backpressure"],
                payload_bytes=sent,toggles_per_hop=changes,active_toggle_rate=changes/(sent*8),
                data_nJ=joules*1e9,data_avg_mW=joules*1e12/info["cycles"])


def run(root,out,baseline=None):
    out.mkdir(parents=True)
    proof=json.loads((root/"summary.json").read_text())
    require(proof["status"]=="PASS" and proof["profile"]==sha(root/"profile.csv")
            and proof["half_profile"]==sha(root/"half.csv"),"qualification")
    rows=[]
    paired=0
    for case in sorted(root.glob("*-*")):
        if not (case/"rtl-half").is_dir():
            continue
        if baseline and (baseline/case.name/"rtl").is_dir():
            for file in ("input.bin","rtl/result.bin"):
                require(sha(case/file)==sha(baseline/case.name/file),"baseline image")
            paired+=1
        rows.extend(activity(case,case/p) for p in ("rtl","rtl-half"))
    require(len(rows)==2*proof["collectives"],"missing activity")
    with (out/"activity.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # The top 256 KiB is a pair of striped 1R1W banks. Lower regions
    # never see native C writes. Enumerate every legal axis combination
    # at maximum K. A smaller K only reduces input occupation.
    axes=dual=0
    for y in range(1,257):
        for x in range(1,256//y+1):
            base=8192-2*x*y
            peak=max(y,x)*min(4096,base//max(y,x))
            require(base>=7680 and peak<=base and not base%2,"overlap")
            dual+=peak>7680
            axes+=1
    write_json(out/"summary.json",dict(cases=len(rows),paired=paired,axis_pairs=axes,
        may_read_top_region=dual,qualification=sha(root/"summary.json"),activity=sha(out/"activity.csv"),
        sensitivity=dict(hops=2,load_fF=200,voltage_V=VOLTAGE,frequency_GHz=1.0,initial_data=0),
        scope="data-only transition estimate, excludes clock, controls, SRAM, leakage and glitches"))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--baseline",type=Path)
    args=ap.parse_args()
    run(args.root,args.out,args.baseline)
