"""Independent pre-price check for each ROM in the original schedule exploration paths."""
from hashlib import sha256
from ..isa import ABI,pack,require
from ..runtime import Device
from .samples import ADMISSION_SEEDS
from ..oracle import make_image, random_inputs, read_tensor, reference, judge


def identity(programs):
    h=sha256()
    for p in programs:
        h.update(len(p).to_bytes(4,"little"))
        h.update(pack(p))
    return h.hexdigest()


class NumericGate:
    def __init__(self, task, dtype=None):
        self.task=task
        self.device=Device()
        self.dtypes=[dtype] if dtype else ["fp16","bf16"]
        self.samples=[]
        self.cache={}
        for family in self.dtypes:
            # Alias-equal operands must receive the same tensor, even at nonzero Shared offsets.
            for seed in ADMISSION_SEEDS:
                aliases={}
                xs=[]
                for b,x in zip(task.inputs,random_inputs(task,family,seed,0.375)):
                    if task.op in ("reciprocal","rsqrt"):
                        x=x.abs()+0.5
                    xs.append(aliases.setdefault(b,x))
                image=make_image(task,xs,family)
                expected=reference(task,xs)
                self.samples.append((family,seed,image,expected))

    def __call__(self,programs):
        key=identity(programs)
        if key not in self.cache:
            self.task.check(programs)
            buf=self.task.output
            lo,hi=buf.base*512,(buf.base+buf.size)*512
            checks=[]
            for dtype,seed,image,expected in self.samples:
                out=self.device.launch(programs,image.copy(),dtype)
                require(image[:lo]==out[:lo] and image[hi:]==out[hi:],"write outside output")
                error=judge(read_tensor(out,buf,dtype),expected)
                checks.append(dict(dtype=dtype,seed=seed,**error))
            self.cache[key]=dict(status="PASS",rom=key,abi=ABI,samples=checks,
                                 profile=self.device.exp_profile)
        return self.cache[key]
