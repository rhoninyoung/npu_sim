"""Independent random and directed tests after schedule selection."""
import unittest
import torch
from npu.kernels import Plan, generate, standalone
from npu.oplab.samples import ADMISSION_SEEDS, HOLDOUT_SEED
from npu.oracle import DTYPES, make_image, random_inputs, read_tensor
from npu.runtime import Device


class Holdout(unittest.TestCase):
    def test_independent_samples(self):
        task=standalone("mm",[(128,128)]*2)
        self.assertNotIn(HOLDOUT_SEED,ADMISSION_SEEDS)
        for dt in ("fp16","bf16"):
            held=random_inputs(task,dt,HOLDOUT_SEED,0.75)
            for seed in ADMISSION_SEEDS:
                base=random_inputs(task,dt,seed,0.375)
                for x,y in zip(base,held,strict=True):
                    # Test for arbitrary scaling without dividing by zero.
                    x,y=x.double().flatten(),y.double().flatten()
                    pivot=x.abs().argmax()
                    self.assertFalse(torch.equal(x*y[pivot],y*x[pivot]))

    def test_tail_cancellation_and_extremes(self):
        task=standalone("mm",[(17,33),(33,17)])
        dev=Device()
        for dt,kind in DTYPES.items():
            a=torch.zeros(17,33,dtype=kind)
            b=torch.ones(33,17,dtype=kind)
            a[0,0],a[0,16],a[0,32]=4096,1,-4096
            a[1,0]=torch.finfo(kind).max
            a[16,32]=torch.finfo(kind).tiny
            expected=torch.zeros(17,17,dtype=kind)
            expected[0,:]=1
            expected[1,:]=torch.finfo(kind).max
            expected[16,:]=torch.finfo(kind).tiny
            for plan in (Plan(),Plan(4,2,2,"column",True,4)):
                got=dev.launch(generate(task,plan),make_image(task,(a,b),dt),dt)
                out=read_tensor(got,task.output,dt)
                self.assertTrue(torch.equal(out.view(torch.int16),expected.view(torch.int16)))
