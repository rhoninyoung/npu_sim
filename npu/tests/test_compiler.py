import json
from pathlib import Path
import tempfile
import unittest
import torch
import torch.nn.functional as F
from npu.compiler import compile_export
from npu.demo import example, put_inputs, read_outputs
from npu.execute import execute, load_package
from npu.frontend import capture
from npu.ir import optimize, place
from npu.isa import sha,write_json
from npu.oracle import judge


class Compiler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)

    def go(self,model,xs,*,fuse=True):
        p=self.path/"aot"
        m=compile_export(torch.export.export(model,xs),p,fuse,False)
        put_inputs(self.path/"in",m,xs)
        execute(p,self.path/"in",self.path/"out")
        expected=model(*xs)
        if not isinstance(expected,tuple):
            expected=(expected,)
        actual=read_outputs(self.path/"out")
        self.assertEqual(len(actual),len(expected))
        for a,e in zip(actual,expected):
            judge(a,e)
        return m

    def test_residual(self):
        m=self.go(*example("residual","fp16"))
        self.assertEqual([r["op"] for r in m["launches"]],["mm_bias_relu","add","layer_norm"])
        self.assertLess(m["placement"]["bytes"],m["placement"]["without_reuse"])

    def test_block(self):
        m=self.go(*example("block","bf16"))
        self.assertEqual([r["after"] for r in m["optimizations"]],["linear","swiglu"])

    def test_fp_ops(self):
        class Math(torch.nn.Module):
            def forward(self,x,y):
                a=x-y
                t=F.gelu(a,approximate="tanh")*0.5+0.25
                return t.sum(1,keepdim=True),t.mean(-1,keepdim=True),t.amax(1,keepdim=True),torch.sigmoid(t)
        self.go(Math(),(torch.rand(3,43).half(),torch.rand(43).half()))

    def test_live_output(self):
        class Fork(torch.nn.Module):
            def forward(self,a,b):
                p=a@b
                return p.relu(),p,p,a
        m=self.go(Fork(),(torch.rand(3,4).half(),torch.rand(4,5).half()))
        self.assertEqual(m["optimizations"],[])

    def test_relu_signed_zero(self):
        class Sign(torch.nn.Module):
            def forward(self,x):
                return torch.tanh(torch.reciprocal(torch.relu(x)))
        self.go(Sign(),(torch.tensor([[-0.,0.,-1.,-float("inf"),1.]],dtype=torch.float16),))

    def test_scalar_cancellation(self):
        class Cancel(torch.nn.Module):
            def forward(self,x):
                return (x+1/3)*1024,(x-(-1/3))*1024
        self.go(Cancel(),(torch.tensor([[-1/3]],dtype=torch.bfloat16),))

    def test_refuse(self):
        class Bad(torch.nn.Module):
            def __init__(self,fn):
                super().__init__()
                self.fn=fn
            def forward(self,a):
                return self.fn(a)
        x=torch.ones(17,13,dtype=torch.float16)
        for fn in [lambda x:x.sin(),lambda x:x.float(),lambda x:x.mean(1),
                   lambda x:F.softmax(x,dim=0),lambda x:torch.add(x,x,alpha=2),lambda x:F.gelu(x)]:
            with self.assertRaises(ValueError):
                capture(torch.export.export(Bad(fn),(x,)))
        with self.assertRaises(ValueError):
            capture(torch.export.export(Bad(lambda x:x.relu()),(x,),dynamic_shapes=({0:torch.export.Dim("m",min=2,max=32)},)))

    def test_package_abi(self):
        manifest = self.go(*example("residual", "fp16"))
        self.assertEqual(manifest["abi"], "npu.v0.2")
        package = self.path / "aot"
        manifest["abi"] = "foreign.v0.2"
        write_json(package / "manifest.json", manifest)
        (package / "manifest.sha256").write_text(sha(package / "manifest.json"))
        with self.assertRaisesRegex(ValueError, "ABI or version mismatch"):
            load_package(package)

    def test_drift(self):
        self.go(*example("decode","fp16"))
        p=self.path/"aot"
        binary=p/"k000/program/c00.bin"
        original=binary.read_bytes()
        binary.write_bytes(bytes(len(original)))
        with self.assertRaisesRegex(ValueError,"program drift"):
            load_package(p)
        binary.write_bytes(original)
        inp=self.path/"in/input000.bin"
        inp.write_bytes(inp.read_bytes()[:-1]+b"\x01")
        with self.assertRaisesRegex(ValueError,"nonzero tail"):
            execute(p,self.path/"in",self.path/"bad")
        self.assertFalse((self.path/"bad").exists())
        m=json.loads((p/"manifest.json").read_text())
        m["placement"]["blocks"]+=1
        write_json(p/"manifest.json",m)
        (p/"manifest.sha256").write_text(sha(p/"manifest.json"))
        with self.assertRaisesRegex(ValueError,"placement"):
            load_package(p)

    def test_conflicting_lifetimes(self):
        model,xs=example("block","fp16")
        g,_=capture(torch.export.export(model,xs))
        for graph in [g,optimize(g)[0]]:
            entries=list(place(graph)["tensors"].values())
            for i,a in enumerate(entries):
                for b in entries[i+1:]:
                    if max(a["first"],b["first"])<=min(a["last"],b["last"]):
                        self.assertTrue(a["base"]+a["blocks"]<=b["base"] or b["base"]+b["blocks"]<=a["base"])
