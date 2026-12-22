"""Compile a static torch.export graph into preflighted NPU AOT launches."""
import argparse
import json
from pathlib import Path
import torch
from .frontend import capture
from .ir import fuse_attention, optimize, place, tasks
from .isa import ABI, ISA_FILE, require, emit_programs, sha, write_json
from .kernels import Plan,generate
from .oracle import pack_tensor
from .panel.isa import eligible
from .tune import search, summarize
from .oplab.gate import NumericGate
from .sim.replay import estimate


def compile_export(ep, dest, fuse=True, tune=True, attention=False, target="explore"):
    require(target in ("explore","blocking-gemm","streaming-gemm"),"target")
    blocking=target!="explore"
    require(not blocking or tune,"blocking-gemm requires target-specific scheduling")
    g,constants=capture(ep)
    original=g
    if fuse:
        g,rules=optimize(g)
    else:
        rules=[]
    if attention:
        g,more=fuse_attention(g)
        rules.extend(more)
    layout=place(g)
    if blocking:
        require(len(g["nodes"])==1 and g["nodes"][0]["op"]=="mm","blocking-gemm supports one pure mm launch")
    path=Path(dest)
    path.mkdir(parents=True)
    write_json(path/"before.json",original)
    write_json(path/"graph.json",g)
    (path/"graph.txt").write_text(str(ep.graph)+"\n")
    manifest=dict(abi=ABI,isa_sha256=sha(ISA_FILE),format=1,graph_sha256=sha(path/"graph.json"),
                  torch_version=str(torch.__version__),optimizations=rules,placement=layout,
                  inputs=[],launches=[],cost="ANALYTICAL_ESTIMATE",measurement="UNMEASURED")
    for i,x in enumerate(g["inputs"]):
        name=x["name"]
        if x["kind"]=="constant":
            const_path=path/f"const{i:03}.bin"
            const_path.write_bytes(pack_tensor(constants[name]))
            manifest["inputs"].append(dict(file=const_path.name,sha256=sha(const_path)))
        else:
            manifest["inputs"].append(dict(file=f"input{i:03}.bin"))
    for i,(n,task) in enumerate(zip(g["nodes"],tasks(g,layout))):
        folder=path/f"k{i:03}"
        folder.mkdir()
        auto = tune and not blocking and len(g["nodes"])==1 and eligible(task)
        if auto:
            plan=Plan(collective=True)
        elif tune:
            result=search(task,dtype=g["dtype"])
            write_json(folder/"selection.json",result)
            if blocking:
                from .tile.target import choose
                result=choose(task,result,layout["blocks"],streaming=target=="streaming-gemm")
                write_json(folder/"blocking.json",result)
                manifest["schedule_target"]=target
                manifest["predicted_rtl_edges"]=result["trials"][result["winner"]]["cycles"]
            plan=Plan(**result["trials"][result["winner"]]["plan"])
        else:
            plan=Plan()
        rotation=result["trials"][result["winner"]].get("rotation") if blocking else None
        if rotation is not None:
            from .tile.stream import generate_stream
            programs=generate_stream(task,plan,rotation)
        else:
            programs=generate(task,plan)
        stats=task.check(programs)
        proof=NumericGate(task,g["dtype"])(programs)
        info=estimate(programs)
        if auto:
            manifest.update(predicted_rtl_edges=info["cycles"], cost=info["status"],
                            shared_layout=info["placement"])
            write_json(folder/"selection.json",dict(instruction="MMA.PANEL",admission=proof,**info))
        emit_programs(programs,folder/"program")
        hashes=[sha(folder/"program"/f"c{c:02}.bin") for c in range(16)]
        manifest["launches"].append(dict(output=n["name"],op=task.op,plan=vars(plan),
                                         sha256=hashes,admission=proof,static_words=stats["static"],**summarize(info)))
        if rotation is not None:
            manifest["launches"][-1]["rotation"]=rotation
    manifest["abstract_cycles"]=sum(k["cycles"] for k in manifest["launches"])
    manifest["dma_bytes"]=sum(k["bytes"] for k in manifest["launches"])
    write_json(path/"manifest.json",manifest)
    (path/"manifest.sha256").write_text(sha(path/"manifest.json")+"\n")
    return manifest


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exported_program",type=Path,help="trusted synthetic .pt2")
    ap.add_argument("new_package",type=Path)
    ap.add_argument("--no-fusion",action="store_true")
    ap.add_argument("--serial",action="store_true")
    ap.add_argument("--attention",action="store_true",help="challenge QK score fusion for N<=128")
    ap.add_argument("--target",choices=["explore","blocking-gemm","streaming-gemm"],default="explore")
    args=ap.parse_args()
    result=compile_export(torch.export.load(args.exported_program),args.new_package,not args.no_fusion,not args.serial,args.attention,args.target)
    print(json.dumps({k:result[k] for k in ("abi","optimizations","abstract_cycles","dma_bytes","predicted_rtl_edges") if k in result}))
