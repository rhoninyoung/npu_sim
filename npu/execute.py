"""AOT host runtime. No torch, numpy, timing simulator, or source graph required."""
import argparse
import json
from pathlib import Path
from .ir import check_ir,place,tasks
from .isa import ABI, ISA_FILE, load_programs, require, sha, write_json
from .kernels import generate,Plan
from .runtime import Device


def load_package(package):
    path=Path(package)
    require((path/"manifest.sha256").read_text().strip()==sha(path/"manifest.json"),"manifest drift")
    m=json.loads((path/"manifest.json").read_text())
    require(m["format"]==1 and m["abi"]==ABI and m["isa_sha256"]==sha(ISA_FILE),"ABI or version mismatch")
    require(sha(path/"graph.json")==m["graph_sha256"],"SSA drift")
    g=json.loads((path/"graph.json").read_text())
    check_ir(g)
    layout=place(g)
    require(layout==m["placement"],"placement mismatch")
    require(len(g["nodes"])==len(m["launches"]) and len(g["inputs"])==len(m["inputs"]),"package arity")
    target=m.get("schedule_target","explore")
    require(target in ("explore","blocking-gemm","streaming-gemm"),"unknown target")
    if target!="explore":
        require(len(g["nodes"])==1 and g["nodes"][0]["op"]=="mm" and layout["blocks"]<=512,
                "blocking target constraints")
    launches=[]
    for i,(n,task,entry) in enumerate(zip(g["nodes"],tasks(g,layout),m["launches"])):
        folder=path/f"k{i:03}"/"program"
        require(entry["op"]==task.op and entry["output"]==n["name"],"launch mismatch")
        require([sha(folder/f"c{c:02}.bin") for c in range(16)]==entry["sha256"],"program drift")
        p=load_programs(folder)
        task.check(p)
        plan=Plan(**entry["plan"])
        if plan.collective:
            require(target=="explore" and len(g["nodes"])==1 and "rotation" not in entry
                    and m.get("shared_layout")=="panel", "collective layout")
        else:
            require("shared_layout" not in m, "unexpected collective layout")
        if target!="explore":
            require(task.output.rows%16==task.output.cols%16==0 and max(map(len,p))<=256,"blocking capacity")
        if "rotation" in entry:
            from .tile.stream import generate_stream
            require(target=="streaming-gemm","unexpected streaming launch")
            expected=generate_stream(task,plan,entry["rotation"])
        else:
            expected=generate(task,plan)
        require(p==expected,"lowering mismatch")
        launches.append(p)
    return g,m,launches


def check_padding(data,shape):
    rows=shape[0] if len(shape)==2 else 1
    cols=shape[-1]
    nr=(cols+15)//16
    require(len(data)==512*nr*((rows+15)//16),"tensor byte length")
    if rows%16 or cols%16:
        for i in range((rows+15)//16):
            for j in range(nr):
                if (i+1)*16<=rows and (j+1)*16<=cols:
                    continue
                offset=(i*nr+j)*512
                for row in range(16):
                    count=min(16,cols-16*j) if 16*i+row<rows else 0
                    k=offset+row*32
                    require(not any(data[k+count*2:k+32]),"nonzero tail in tile")


def execute(package, inputs, dest, keep=False, callback=None):
    path=Path(package)
    g,m,programs=load_package(path)
    layout=m["placement"]
    image=bytearray(layout["bytes"])
    def span(name):
        info=layout["tensors"][name]
        return slice(info["base"]*512,(info["base"]+info["blocks"])*512)
    for i,(x,info) in enumerate(zip(g["inputs"],m["inputs"])):
        const=x["kind"]=="constant"
        file=f"const{i:03}.bin" if const else f"input{i:03}.bin"
        require(info["file"]==file,"input path")
        src=(path if const else Path(inputs))/file
        if const:
            require(sha(src)==info["sha256"],"constant drift")
        data=src.read_bytes()
        check_padding(data,x["shape"])
        image[span(x["name"])]=data
    device=Device()
    outputs=[]
    dest=Path(dest)
    dest.mkdir(parents=True)
    for i,p in enumerate(programs):
        previous=bytes(image) if keep or callback else None
        device.launch(p,image,g["dtype"])
        node=g["nodes"][i]
        check_padding(image[span(node["name"])],node["shape"])
        if keep:
            (dest/f"k{i:03}.in").write_bytes(previous)
            (dest/f"k{i:03}.out").write_bytes(image)
        if callback:
            callback(i,p,previous,bytes(image))
    shapes=check_ir(g)
    for i,name in enumerate(g["outputs"]):
        blob=image[span(name)]
        file=dest/f"output{i:03}.bin"
        file.write_bytes(blob)
        outputs.append(dict(file=file.name,name=name,shape=shapes[name],sha256=sha(file)))
    result=dict(status="PASS",abi=ABI,dtype=g["dtype"],backend="NPU CModel",
                exp_profile=device.exp_profile,launches=len(programs),outputs=outputs,manifest_sha256=sha(path/"manifest.json"))
    write_json(dest/"result.json",result)
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("package",type=Path)
    ap.add_argument("inputs",type=Path)
    ap.add_argument("new_output",type=Path)
    ap.add_argument("--keep-images",action="store_true")
    args=ap.parse_args()
    print(json.dumps(execute(args.package,args.inputs,args.new_output,args.keep_images)))
