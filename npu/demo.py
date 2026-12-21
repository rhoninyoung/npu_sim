"""Synthetic export, AOT compile, standalone host run and independent oracle comparison."""
import argparse
import json
from pathlib import Path
import subprocess
import torch
import torch.nn.functional as F
from torch import nn
from .compiler import compile_export
from .isa import write_json, require, sha
from .kernels import Buffer
from .oracle import DTYPES, judge, pack_tensor,read_tensor
from .sim.replay import DEFAULT_BINARY, replay


class Block(nn.Module):
    """Single-head attention and residual gated MLP. Small dimensions exercise tails."""
    def __init__(self,d=32,h=53):
        super().__init__()
        self.q=nn.Linear(d,d,bias=False)
        self.k=nn.Linear(d,d,bias=False)
        self.v=nn.Linear(d,d,bias=False)
        self.o=nn.Linear(d,d,bias=False)
        self.gate=nn.Linear(d,h,bias=False)
        self.up=nn.Linear(d,h,bias=False)
        self.down=nn.Linear(h,d,bias=False)
        self.gain=nn.Parameter(torch.ones(d))

    def forward(self,x):
        z=F.rms_norm(x,(32,),self.gain,1e-5)
        scores=(self.q(z)@self.k(z).T)*(32**-0.5)
        prob=F.softmax(scores,dim=-1)
        y=x+self.o(prob@self.v(z))
        t=F.rms_norm(y,(32,),self.gain,1e-5)
        return y+self.down(F.silu(self.gate(t))*self.up(t)),prob


class Residual(nn.Module):
    def forward(self,x,w,b):
        hidden=(x@w+b).relu()
        return F.layer_norm(hidden+x,(x.shape[-1],),eps=1e-5),hidden


class Decode(nn.Module):
    """One query against a supplied prefix. No hidden cache mutation."""
    def forward(self,q,k,v):
        p=torch.softmax((q@k.T)*(32**-0.5),dim=-1)
        return p@v,p


def example(name,dtype,seed=20261219):
    torch.manual_seed(seed)
    model,shapes={"block":(Block(),[(37,32)]),
                  "residual":(Residual(),[(65,48),(48,48),(48,)]),
                  "decode":(Decode(),[(1,32),(113,32),(113,32)])}[name]
    xs=tuple((torch.randn(*s)*0.25).to(DTYPES[dtype]) for s in shapes)
    return model.eval().to(DTYPES[dtype]),xs


def put_inputs(path,manifest,values):
    path.mkdir(parents=True)
    files=[x["file"] for x in manifest["inputs"] if "sha256" not in x]
    require(len(values)==len(files),"demo arity")
    for name,x in zip(files,values):
        (path/name).write_bytes(pack_tensor(x))


def read_outputs(path):
    result=json.loads((path/"result.json").read_text())
    return [read_tensor((path/y["file"]).read_bytes(),Buffer(tuple(y["shape"]),0),result["dtype"])
            for y in result["outputs"]]


def demo(name,dtype,out,mesh=None,host="python3"):
    torch.set_num_threads(1)
    model,inputs=example(name,dtype)
    out.mkdir(parents=True)
    export=out/"synthetic.pt2"
    ep=torch.export.export(model,inputs,strict=True)
    torch.export.save(ep,export)
    ep=torch.export.load(export)
    with torch.no_grad():
        expected=model(*inputs)
        for y,z in zip(expected,ep.module()(*inputs)):
            torch.testing.assert_close(y,z,rtol=0,atol=0)
    report=dict(name=name,dtype=dtype,source="torch.export synthetic",torch_version=str(torch.__version__),
                seed=20261219,pt2_sha256=sha(export),variants={},measurement="UNMEASURED")
    reference=None
    variants=[("serial",False,False),("scheduled",False,True),("fused",True,True)]
    if name!="residual":
        variants.append(("attention",True,True))
    for variant,fuse,tune in variants:
        folder=out/variant
        package=folder/"aot"
        m=compile_export(ep,package,fuse,tune,variant=="attention")
        put_inputs(folder/"inputs",m,inputs)
        subprocess.run([host,"-S","-m","npu.execute",package,folder/"inputs",folder/"result","--keep-images"],
                       check=True,stdout=subprocess.PIPE)
        actual=read_outputs(folder/"result")
        require(len(actual)==len(expected),"output arity")
        if reference is None:
            reference=actual
        for y,z in zip(reference,actual):
            require(torch.equal(y.view(torch.int16),z.view(torch.int16)),"optimization changed result bits")
        verdict=[judge(y,z) for y,z in zip(actual,expected)]
        row=dict(launches=len(m["launches"]),optimizations=m["optimizations"],
                 shared=m["placement"]["bytes"],unreused=m["placement"]["without_reuse"],
                 dma_bytes=m["dma_bytes"],proxy_cycles=m["abstract_cycles"],numeric=verdict,
                 output_sha256=[sha(folder/"result"/f"output{i:03}.bin") for i in range(len(actual))])
        if mesh:
            cycles=[]
            for i,k in enumerate(m["launches"]):
                p=package/f"k{i:03}"/"program"
                result=replay(p,folder/"sim"/f"k{i:03}",mesh_binary=mesh,shared_blocks=m["placement"]["blocks"])
                require(k["dynamic"]==result["dynamic"] and k["bytes"]==result["bytes"],"model accounting")
                cycles.append(result["cycles"])
            row.update(linked_cycles=sum(cycles),per_launch=cycles,
                       grade="HYBRID_ESTIMATE; serialized launches; no host or DDR time")
        report["variants"][variant]=row
        print(name,dtype,variant,row["launches"],row["dma_bytes"],row["proxy_cycles"],row.get("linked_cycles"),flush=True)
    criterion="linked_cycles" if mesh else "proxy_cycles"
    report["winner"]=min(report["variants"],key=lambda k:(report["variants"][k][criterion],report["variants"][k]["dma_bytes"]))
    report["criterion"]=criterion
    write_json(out/"summary.json",report)
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("new_output",type=Path)
    ap.add_argument("--model",choices=["block","residual","decode"],default="block")
    ap.add_argument("--dtype",choices=DTYPES,default="fp16")
    ap.add_argument("--mesh",type=Path,nargs="?",const=DEFAULT_BINARY)
    ap.add_argument("--host",default="python3")
    args=ap.parse_args()
    demo(args.model,args.dtype,args.new_output,args.mesh,args.host)
