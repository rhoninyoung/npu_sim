"""Compile non-integer GEMM from a real torch.export and run the concurrent RTL."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch
from .check import run
from ..compiler import compile_export
from ..demo import put_inputs,read_outputs
from ..execute import load_package
from ..isa import require,write_json,sha
from ..oracle import DTYPES,judge


class Gemm(torch.nn.Module):
    def forward(self,x,w):
        return x @ w


def main(root):
    torch.set_num_threads(1)
    path=root/"array-aot"
    path.mkdir()
    results=[]
    for dtype,dt in DTYPES.items():
        out=path/dtype
        out.mkdir()
        gen=torch.Generator().manual_seed(2741)
        xs=tuple((torch.randn(s,generator=gen)*0.5).to(dt) for s in ((64,48),(48,64)))
        ep=torch.export.export(Gemm(),xs,strict=True)
        torch.export.save(ep,out/"source.pt2")
        # Explicitly exercise the original XY-only Icarus fixture here.
        # The default ROM-driven collective is tested by panel.native_check.
        m=compile_export(ep,out/"aot",target="blocking-gemm")
        put_inputs(out/"inputs",m,xs)
        subprocess.run([sys.executable,"-S","-m","npu.execute",out/"aot",out/"inputs",out/"reference",
                        "--keep-images"],check=True,stdout=subprocess.PIPE)
        a=read_outputs(out/"reference")[0]
        proof=judge(a,(xs[0].float() @ xs[1].float()).to(dt))
        g,_,programs=load_package(out/"aot")
        require(len(programs)==1 and g["nodes"][0]["op"]=="mm","unexpected graph")
        rtl=run(out/"rtl",(root/"array16/array.vvp").resolve(),16,dtype,programs[0],
                (out/"reference/k000.in").read_bytes(),(out/"reference/k000.out").read_bytes())
        require(rtl["program_sha256"]==m["launches"][0]["sha256"],"compiled ROM drift")
        require(rtl["fma"]==196608,"MMA coverage")
        results.append(dict(dtype=dtype,oracle=proof,active=sum(len(c)>1 for c in programs[0]),
                            export_sha256=sha(out/"source.pt2"),rtl=rtl))
    write_json(path/"summary.json",dict(status="PASS",shape=[64,64,48],seed=2741,cases=results))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    main(ap.parse_args().root)
