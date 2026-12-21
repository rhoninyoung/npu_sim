"""Reprice the same binaries before considering ISA or hardware changes."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from npu.isa import load_programs, require, write_json
from npu.sim.replay import Profile, replay, DEFAULT_BINARY
from npu.tune import summarize

OPTIONS={
    "reference":{},
    "serial_k":{"mma_interval":16,"acc_latency":16},
    "k4":{"mma_interval":4},
    "tdma16":{"tdma_interval":16},
    "local128":{"local_width":128},
    "direct32":{"df_width":32},
    "stripe8":{"placement":"stripe8"},
    "sfu32":{"sfu_lanes":32},
    "vp64":{"vp_lanes":64},
    "vlm1":{"vlm_words":1},
    "supply":{"local_width":128,"tdma_interval":16},
    "supply_serial_k":{"local_width":128,"tdma_interval":16,"mma_interval":16,"acc_latency":16},
}


def main(out,mesh):
    path=out/"reprice"
    path.mkdir()
    rows=[]
    for case in ("square128","prefill","decode","softmax","rms"):
        kernel=out/"kernels"/case
        result=json.loads((kernel/"verdict.json").read_bytes())
        trial=kernel/f'trial-{result["feedback"]["winner"]:02}'
        image_size=(trial/"input.bin").stat().st_size
        control=json.loads((trial/"sim/summary.json").read_bytes())
        for key,options in OPTIONS.items():
            if case not in ("square128","prefill","decode") and key in ("serial_k","k4","supply_serial_k"):
                continue
            if case in ("square128","prefill","decode") and key=="sfu32":
                continue
            if key=="reference":
                info=control
            else:
                info=replay(trial/"program",path/case/key,mesh_binary=mesh,profile=Profile(**options),
                            shared_blocks=image_size//512,compare_trace=(trial/"cmodel/trace.csv",trial/"rtl/trace.csv"))
            require(info["profile"]==asdict(Profile(**options)) and info["program_sha256"]==control["program_sha256"]
                    and info["bytes"]==control["bytes"] and info["mesh_sha256"]==control["mesh_sha256"],
                    "not a fixed-program comparison")
            critical=info["per_core"][info["critical_core"]]
            require(sum(critical["stalls"].values())+critical["instructions"]==info["cycles"],"unaccounted cycles")
            rows.append(dict(case=case,variant=key,**summarize(info),delta=info["cycles"]-control["cycles"],
                             critical_instructions=critical["instructions"],
                             critical_wait=critical["stalls"].get("WAIT",0),rounds=info["rounds"]))
        print(case,[r["cycles"] for r in rows if r["case"]==case],flush=True)
    write_json(path/"summary.json",dict(grade="HYBRID_ESTIMATE",measurement="UNMEASURED",
               policy="fixed ROMs, common abstract timebase, no PPA estimate",options=OPTIONS,rows=rows))
    with (path/"results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--mesh-binary",type=Path,default=DEFAULT_BINARY)
    args=ap.parse_args()
    main(args.out,args.mesh_binary)
