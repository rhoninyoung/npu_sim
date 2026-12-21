import unittest
import torch
from npu.runtime import Device
from npu.kernels import Plan, standalone, generate
from npu.oracle import make_image, read_tensor, random_inputs, reference, judge


class Kernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device=Device()
        torch.set_num_threads(1)

    def exercise(self,task,dtype,inputs=None,exact=False):
        xs=inputs or random_inputs(task,dtype,44)
        expected=reference(task,xs)
        original=make_image(task,xs,dtype)
        baseline=None
        for plan in (Plan(),Plan(4,2,4,"snake",True,4),Plan(3,3,2,"column",False,2)):
            p=generate(task,plan)
            task.check(p)
            out=self.device.launch(p,original.copy(),dtype)
            judge(read_tensor(out,task.output,dtype),expected,exact)
            self.assertEqual(out[:task.output.base*512],original[:task.output.base*512])
            if baseline is not None:
                self.assertEqual(baseline,out)
            baseline=out

    def test_gemm(self):
        for dtype in ("bf16","fp16"):
            for op,shapes in [("mm",[(1,117),(117,36)]),("mm_bias_relu",[(67,48),(48,85),(85,)]),
                              ("linear",[(54,17),(64,17),(64,)]),("linear_silu",[(18,19),(7,19)]),
                              ("mm_bias_silu",[(33,64),(64,33),(1,33)]),("mm",[(128,128)]*2)]:
                self.exercise(standalone(op,shapes),dtype)

    def test_element(self):
        s=(135,79)
        for op in ["transpose","relu","silu","sigmoid","exp","gelu_tanh","neg","tanh","copy"]:
            self.exercise(standalone(op,[s]),"fp16")
        for op,b in [("minimum",s),("add",(79,)),("sub",(135,1)),("mul",(1,79)),("swiglu",s)]:
            self.exercise(standalone(op,[s,b]),"bf16")

    def test_rows(self):
        for dtype in ("fp16","bf16"):
            for n in (1,17,135):
                for op in ("rms_norm","layer_norm","sum","mean","amax","softmax"):
                    cnt={"rms_norm":1,"layer_norm":2}.get(op,0)
                    t=standalone(op,[(31,n)]+[(n,)]*cnt,**({"eps":1e-5} if cnt else {}))
                    self.exercise(t,dtype)
        x=-1000+torch.arange(19,dtype=torch.float16).repeat(3,1)
        self.exercise(standalone("softmax",[(3,19)]),"fp16",(x,))

    def test_reject(self):
        for op,shapes in [("unknown",[(1,)]),("mm",[(1,3),(2,3)]),("add",[(12,9),(11,9)]),
                          ("softmax",[(0,1)]),("exp",[(4096,4096)])]:
            with self.assertRaises(ValueError):
                standalone(op,shapes)
