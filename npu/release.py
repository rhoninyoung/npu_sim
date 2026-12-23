"""Build a fresh, revision-bound evidence ledger. Never import a historical PASS."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from .isa import ABI, ISA_FILE, require, sha, write_json
from .qualify import STAGES
from .runtime import DEFAULT_LIB, Device
from .sim.replay import DEFAULT_BINARY
from .tensor import STAGES as LATENCY, MMA_II, MAC_PER_TILE

PY=sys.executable


def output(*args):
    return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()


def identity():
    # Include new source files before the first commit too. A dirty run
    # remains diagnostic and cannot claim to represent the named commit.
    paths=output("git","ls-files","--cached","--others","--exclude-standard","--",
                 "npu","Makefile","CMakeLists.txt","requirements.lock").splitlines()
    return dict(revision=output("git","rev-parse","HEAD"),
                dirty=bool(output("git","status","--porcelain")),
                files={p:sha(p) for p in paths if Path(p).is_file()})


REQUIRED=("build","network","control","tensor","operators","mixed","local_sta","full_native",
          "qualification","review",*STAGES)


def grade(initial,current,state):
    statuses={item["status"] for item in state.values()}
    if initial!=current or "FAIL" in statuses:
        return "FAIL"
    if initial["dirty"] or statuses!={"PASS"} or not set(REQUIRED)<=set(state):
        return "PARTIAL"
    return "SOFTWARE_VERIFIED"


def record(root,full,sta):
    require(not root.is_absolute(),"use a new relative directory for the Yosys runner")
    root.mkdir(parents=True)
    initial=identity()
    state={name:dict(status="NOT_RUN") for name in REQUIRED}
    report=dict(source=initial,abi=ABI,isa=sha(ISA_FILE),tile_latency=LATENCY,ii=MMA_II,
                mac_per_core=MAC_PER_TILE,stages=state,physical_signoff="PENDING",
                measurement="UNMEASURED",status="INCOMPLETE",tools=dict(
                    python=sys.version,verilator=output("verilator","--version"),
                    iverilog=output("iverilog","-V").splitlines()[0],
                    cmake=output("cmake","--version").splitlines()[0],
                    compiler=output("c++","--version").splitlines()[0],
                    mesh=sha(DEFAULT_BINARY),opensta=sha(sta)))
    env=dict(os.environ,NPU_BUILD=str((root/"host").resolve()),
             NPU_FIXED_BUILD=str((root/"qualification-fixed").resolve()))
    dest=root/"ledger.json"
    write_json(dest,report)

    def stage(name,jobs,artifacts):
        log=root/(name+".log")
        entry=state[name]
        entry["status"]="RUNNING"
        print("START",name,flush=True)
        try:
            with log.open("x") as f:
                for job in jobs:
                    command=list(map(str,job))
                    print(json.dumps(command),file=f,flush=True)
                    subprocess.run(command,env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
            entry["artifacts"]={str(p):sha(root/p) for p in artifacts}
            entry["status"]="PASS"
            print("PASS",name,flush=True)
        except Exception as exc:
            entry.update(status="FAIL",error=str(exc))
            print("FAIL",name,log,flush=True)
        finally:
            if log.exists():
                entry["log_sha256"]=sha(log)

    lib=DEFAULT_LIB.name
    stage("build",[["make","test"],["cmake","-S",".","-B",root/"fixed","-DNPU_FIXED_EXP=ON",
          "-DBUILD_TESTING=OFF","-DCMAKE_BUILD_TYPE=Release"],["cmake","--build",root/"fixed","-j4"]],
          ["host/"+lib,"fixed/"+lib,"host/Testing/Temporary/LastTest.log"])
    write_json(dest,report)
    require(state["build"]["status"]=="PASS","build failed")
    report["math"]={tag:Device((root/tag/lib).resolve()).exp_profile for tag in ("host","fixed")}
    require(report["math"]=={"host":"exp.host_float","fixed":"exp.q56.v1"},"math drift")
    exe=root/"obj/Vnpu_isa_array"
    checks=[
        ("network",[["make","network"]],[]),
        ("control",[[PY,"npu/rtl/tests.py",root/"control","--long"]],[]),
        ("mixed",[["bash","npu/panel/build_isa.sh",root/"obj"],
            [PY,"-m","npu.integration.array_check",root/"mixed",exe,"--fixed",root/"fixed"],
            [PY,"-m","npu.analysis.ports",root/"ports",exe],
            ["env",f"NPU_BUILD={(root/'fixed').resolve()}",PY,"-m","npu.integration.chains",root/"chains",exe]],
            ["obj/Vnpu_isa_array","mixed/summary.json","ports/summary.json","chains/summary.json"]),
        ("tensor",[[PY,"-m","npu.tile.tensor_check",root/"tensor"]],["tensor/summary.json"]),
        ("local_sta",[[PY,"-m","npu.panel.bounds",root/"bounds"],
            [PY,"-m","npu.experiments.control_sta",root/"sta",sta],
            [PY,"-m","npu.experiments.fma_sta",root/"fma",sta]],
            ["sta/summary.json","fma/summary.json"]),
        ("operators",[[PY,"-m","npu.oplab.coverage",root/"basic"],
            [PY,"-m","npu.oplab.round",root/"ops","--basic",root/"basic"],
            [PY,"-m","npu.oplab.publish",root/"basic",root/"ops",root/"candidate","--epoch","3"]],
            ["basic/summary.json","ops/summary.json","candidate/catalog.json"])]
    with ThreadPoolExecutor(3) as pool:
        futures=[pool.submit(stage,*item) for item in checks]
        for job in futures:
            job.result()
    write_json(dest,report)
    if full:
        stage("full_native",[[PY,"-m","npu.panel.native_check",root/"native"]],["native/summary.json"])
        q=root/"qualification"
        stage("qualification",[[PY,"-m","npu.qualify",q]],[])
        for name in STAGES:
            marker=q/(name+".pass.json")
            if marker.exists():
                row=json.loads(marker.read_bytes())
                require(row==dict(stage=name,status="PASS"),"incorrect stage marker")
                state[name]=dict(status="PASS",marker=sha(marker))
        if state["qualification"]["status"]=="PASS":
            stage("review",[[PY,"-m","npu.review",q,"--deep"]],[])
    current=identity()
    report.update(same_source=current==initial,status=grade(initial,current,state))
    write_json(dest,report)
    print(dest,report["status"],flush=True)
    require(report["status"]!="FAIL" and (not full or report["status"]=="SOFTWARE_VERIFIED"),
            "incomplete requested scope or changed source")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--sta",type=Path,default=Path("runs/elastic/OpenSTA/app/sta"))
    args=parser.parse_args()
    record(args.out,args.full,args.sta)
