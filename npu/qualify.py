"""Run evidence stages from project root. A stage always creates its own new paths."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from .isa import ROOT, require, write_json
from .runtime import BUILD
from .sim.replay import DEFAULT_BINARY

PY=sys.executable
STAGES=("contract","kernels","graphs","fabric","standalone","integration","capacity","exp","cluster","graph_rtl","reprice","sfu","transformer","fixed","fixed_kernels","regression","local","array","rerank","rtl_search","promote","stream","correlate","kit")


def run_stage(name, path, mesh):
    logs=path/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    def run(label,*cmd,output=None):
        file=logs/f"{label}.log"
        print("START",label,flush=True)
        with file.open("x") as f:
            result=subprocess.run([str(x) for x in cmd],stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{label} failed. See {file}\n"+file.read_text()[-1400:])
        if output:
            write_json(path/output,json.loads(file.read_text()))
        print("PASS",label,flush=True)
    def winner(case):
        d=path/"kernels"/case
        r=json.loads((d/"verdict.json").read_text())
        return d/f'trial-{r["feedback"]["winner"]:02}',r["dtype"]
    if name=="contract":
        run("source",PY,"-m","npu.fixtures",output="source.json")
        run("unit","ctest","--test-dir",BUILD,"-V","--output-on-failure")
        run("challenge",PY,"-m","npu.challenge.check","--out",path/"challenge.json")
        run("timing",PY,"npu/sim/tests.py",mesh)
        for pat in ["stride8","xor_collision"]:
            run(pat,PY,"npu/sim/sweep.py",path/pat,"--mesh-binary",mesh,"--pattern",pat,"--cmodel",BUILD/"npu-sim")
    elif name=="kernels":
        run("kernels",PY,"-m","npu.bench",path/"kernels","--mesh-binary",mesh)
    elif name=="graphs":
        for model in ("block","decode","residual"):
            for dtype in ("fp16","bf16"):
                label=f"{model}-{dtype}"
                run(label,PY,"-m","npu.demo",path/"graphs"/label,"--model",model,"--dtype",dtype,"--mesh",mesh)
    elif name=="fabric":
        for case in ("square128","prefill"):
            trial,_=winner(case)
            run("fabric-"+case,PY,"npu/fabric/check.py",trial,path/("fabric-"+case))
    elif name=="standalone":
        run("control",PY,"npu/rtl/tests.py",path/"control","--long")
        run("lint","verilator","--lint-only","--top-module","m16_cluster","-Wall",*sorted((ROOT/"rtl").glob("m16_*.sv")))
        run("float",PY,"npu/float/check.py",path/"float","--lanes",1,2,4,8,16)
        run("vector",PY,"npu/vector/check.py",path/"vector")
        run("float_square128",PY,"npu/float/feedback.py",path/"float_square128")
    elif name=="integration":
        run("integration",PY,"npu/integration/tests.py",path/"integration")
        for case in ("square128","prefill","decode","rms","layer","transpose","vector"):
            trial,dtype=winner(case)
            run("system-"+case,PY,"npu/integration/check.py",trial/"program",trial/"input.bin",
                trial/"cmodel/shared.bin",dtype,path/("system-"+case))
    elif name=="rtl_search":
        run("rtl-search",PY,"-m","npu.tile.search",path,"--mesh-binary",mesh)
    elif name=="stream":
        run("stream",PY,"-m","npu.tile.early",path,"--mesh-binary",mesh)
    elif name=="kit":
        run("kit",PY,"-m","npu.tile.package",path)
    elif name=="promote":
        run("promote",PY,"-m","npu.tile.promote",path)
    elif name=="correlate":
        run("correlate",PY,"-m","npu.tile.correlate",path)
    elif name=="rerank":
        run("rerank",PY,"-m","npu.tile.rerank",path)
    elif name=="local":
        local=path/"local"
        local.mkdir()
        src=["npu/tile/m16_local.sv","npu/tile/local_tb.sv"]
        run("local-icarus-build","iverilog","-g2012","-s","local_tb","-o",local/"local.vvp",*src)
        run("local-iverilog","vvp",local/"local.vvp")
        run("local-verilator-build","verilator","--binary","--timing","-Wall","-j","4","--Mdir",local/"obj",
            "--top-module","local_tb",*src)
        run("local-verilator",local/"obj/Vlocal_tb")
        run("local-compare",PY,"-m","npu.tile.compare",path,"--local")
    elif name=="array":
        trial,_=winner("square128")
        # Allow importing independently executed array experiments after full validation.
        if not (path/"array1").exists():
            run("array1",PY,"npu/tile/check.py",path/"array1","--cores",1)
        if not (path/"array16").exists():
            run("array16",PY,"npu/tile/check.py",path/"array16","--cores",16,"--square128",trial)
        if not (path/"array-aot").exists():
            run("array-aot",PY,"-m","npu.tile.aot",path)
        from .review import check_array
        check_array(path)
        run("array-compare",PY,"-m","npu.tile.compare",path)
    elif name=="regression":
        run("regression",PY,"-m","npu.regress",path,"--mesh-binary",mesh)
    elif name=="fixed_kernels":
        for case in ("softmax","swiglu","gelu"):
            trial,dtype=winner(case)
            run("fixed-"+case,PY,"npu/integration/exp_check.py",trial/"program",trial/"input.bin",
                trial/"cmodel/shared.bin",dtype,path/("fixed-"+case),"--fixed-exp")
    elif name=="fixed":
        second=Path(os.environ.get("NPU_FIXED_BUILD",ROOT.parent/"build-q56")).resolve()
        require(second!=BUILD,"fixed and host profiles need separate build directories")
        run("fixed-build","cmake","-S","npu","-B",second,"-DCMAKE_BUILD_TYPE=Release",
            f"-DPython3_EXECUTABLE={PY}","-DMESH16_FIXED_EXP=ON")
        run("fixed-compile","cmake","--build",second,"-j4")
        run("fixed-ctest","ctest","--test-dir",second,"-V","--output-on-failure")
        run("fixed-scalar",PY,"npu/exp/fixed_check.py",path/"fixed-scalar")
        run("fixed-cancel",PY,"npu/integration/fixed_check.py",path/"fixed-cancel")
        run("fixed-profile",PY,"-m","npu.fixed_profile",path,"--fixed-build",second)
    elif name=="sfu":
        run("exp-challenge",PY,"npu/integration/exp_challenge.py",path/"exp-challenge")
        run("sfu-tests",PY,"npu/integration/exp_tests.py",path/"sfu-tests")
        for case in ("softmax","swiglu","gelu"):
            trial,dtype=winner(case)
            run("sfu-"+case,PY,"npu/integration/exp_check.py",trial/"program",trial/"input.bin",
                trial/"cmodel/shared.bin",dtype,path/("system-"+case))
        run("decimal",PY,"npu/integration/exp_audit.py",*(path/("system-"+k) for k in ("softmax","swiglu","gelu")),
            "--output",path/"decimal.json")
    elif name=="transformer":
        for dt in ("fp16","bf16"):
            for model in ("decode","block"):
                tag=f"{model}-{dt}"
                folder=path/"graphs"/tag
                variant=json.loads((folder/"summary.json").read_bytes())["winner"]
                run("rtl-"+tag,PY,"-m","npu.rtl_graph",folder/variant,path/("rtl-"+tag),"--experimental-exp")
    elif name=="reprice":
        run("reprice",PY,"-m","npu.analysis.reprice",path,"--mesh-binary",mesh)
    elif name=="cluster":
        run("cluster",PY,"npu/fabric/cluster.py",path/"cluster")
    elif name=="graph_rtl":
        for dt in ("fp16","bf16"):
            run("rtl-residual-"+dt,PY,"-m","npu.rtl_graph",path/"graphs"/("residual-"+dt)/"fused",path/("rtl-residual-"+dt))
    elif name=="capacity":
        run("capacity",PY,"npu/analysis/capacity.py",path/"graphs",path/"capacity")
    elif name=="exp":
        run("exp",PY,"npu/exp/check.py",path/"exp")
    write_json(path/f"{name}.pass.json",dict(stage=name,status="PASS"))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--mesh-binary",type=Path,default=DEFAULT_BINARY)
    ap.add_argument("--stage",action="append",choices=STAGES)
    args=ap.parse_args()
    require(Path.cwd()==ROOT.parent,"run from project root")
    env=os.environ
    env.update(PYTHONDONTWRITEBYTECODE="1",NPU_BUILD=str(BUILD))
    base=args.out.resolve()
    base.mkdir(parents=True,exist_ok=bool(args.stage))
    def sequence(stages):
        for stage in stages:
            run_stage(stage,base,args.mesh_binary.resolve())
    if args.stage:
        sequence(args.stage)
    else:
        with ThreadPoolExecutor(5) as pool:
            # Place producers first so no worker waits for an unscheduled dependency.
            k=pool.submit(sequence,("kernels",))
            g=pool.submit(sequence,("graphs",))
            def after(dep,*jobs):
                dep.result()
                sequence(jobs)
            arithmetic=pool.submit(sequence,("standalone","exp"))
            transport=pool.submit(sequence,("contract","cluster","local"))
            sanitized=pool.submit(after,k,"regression")
            def finish_array():
                transport.result()
                sanitized.result()
                sequence(("array","rerank","rtl_search","promote","stream","correlate","kit"))
            futures=[k,g,arithmetic,transport,sanitized,
                     pool.submit(finish_array),
                     pool.submit(after,k,"integration"),
                     pool.submit(after,g,"transformer"),
                     pool.submit(after,k,"fabric","reprice","sfu","fixed_kernels"),
                     pool.submit(after,g,"capacity","graph_rtl","fixed")]
            for f in futures:
                f.result()
