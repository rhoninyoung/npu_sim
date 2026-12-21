"""Host boundary and independent reference computation. Never used as a fallback."""
import sys
import torch
import torch.nn.functional as F
from .isa import require
from .kernels import Buffer

DTYPES={"fp16":torch.float16,"bf16":torch.bfloat16}
NAMES={v:k for k,v in DTYPES.items()}


def pack_tensor(tensor):
    require(tensor.dtype in NAMES and sys.byteorder=="little","unsupported dtype or endian")
    b=Buffer(tuple(tensor.shape),0)
    x=torch.zeros((b.m*16,b.n*16),dtype=tensor.dtype)
    x[:b.rows,:b.cols]=tensor.detach().reshape(b.rows,b.cols)
    return x.reshape(b.m,16,b.n,16).transpose(1,2).contiguous().view(torch.int16).numpy().tobytes()


def read_tensor(image,b,dtype,check_padding=True):
    require(len(image)>=(b.base+b.size)*512,"short Shared image")
    buf=bytearray(image[b.base*512:(b.base+b.size)*512])
    t=torch.frombuffer(buf,dtype=DTYPES[dtype]).reshape(b.m,b.n,16,16).transpose(1,2).reshape(b.m*16,b.n*16)
    if check_padding:
        require(not torch.count_nonzero(t[b.rows:].view(torch.int16)).item()
                and not torch.count_nonzero(t[:,b.cols:].view(torch.int16)).item(),"nonzero padding")
    return t[:b.rows,:b.cols].clone().reshape(b.shape)


def make_image(task,inputs,dtype):
    image=bytearray((b'\x00\x7e' if dtype=="fp16" else b'\xc0\x7f')*(task.blocks*256))
    require(len(inputs)==len(task.inputs),"input arity")
    for b,x in zip(task.inputs,inputs):
        require(x.dtype==DTYPES[dtype] and tuple(x.shape)==b.shape,"input mismatch")
        image[b.base*512:(b.base+b.size)*512]=pack_tensor(x)
    return image


def random_inputs(task,dtype,seed,scale=0.375):
    rng=torch.Generator().manual_seed(seed)
    return tuple((torch.randn(b.shape,generator=rng)*scale).to(DTYPES[dtype]) for b in task.inputs)


def reference(t,values):
    op=t.op
    x,*rest=values
    dt=x.dtype
    if op=="score_softmax":
        s=(x.float() @ rest[0].float().T).to(dt)
        return torch.softmax((s.float()*t.attrs["value"]).to(dt).float(),-1).to(dt)
    if op.startswith("mm"):
        y=(x.float() @ rest[0].float()).to(dt)
        if "bias" in op:
            y=y+rest[1]
    elif op.startswith("linear"):
        y=F.linear(x.float(),rest[0].float(),rest[1].float().reshape(-1) if len(rest)>1 else None).to(dt)
    elif op=="swiglu":
        return F.silu(x.float()).to(dt)*rest[0]
    elif op=="rms_norm":
        return F.rms_norm(x.float(),(x.size(-1),),rest[0].float() if rest else None,t.attrs['eps']).to(dt)
    elif op=="layer_norm":
        return F.layer_norm(x.float(),(x.size(-1),),rest[0].float() if rest else None,
                            rest[1].float() if len(rest)>1 else None,t.attrs['eps']).to(dt)
    elif op in ("mean","sum","amax","softmax"):
        if op=="softmax":
            return torch.softmax(x.float(),-1).to(dt)
        return getattr(torch,op)(x.float(),dim=-1,keepdim=True).to(dt)
    elif op in ("offset","scale"):
        return (x.float()*t.attrs["value"] if op=="scale" else x.float()+t.attrs["value"]).to(dt)
    elif op=="transpose":
        return x.T
    elif op=="copy":
        return x
    elif op=="gelu_tanh":
        return F.gelu(x.float(),approximate="tanh").to(dt)
    elif op=="silu":
        return F.silu(x.float()).to(dt)
    else:
        return getattr(torch,op)(x.float(),*(v.float() for v in rest)).to(dt)
    if op.endswith("_relu"):
        return y.relu()
    if op.endswith("_silu"):
        return F.silu(y.float()).to(dt)
    return y


def judge(actual,expected,exact=False):
    require(actual.shape==expected.shape and actual.dtype==expected.dtype,"shape/dtype mismatch")
    require(torch.isfinite(actual).all().item() and torch.isfinite(expected).all().item(),"nonfinite sample")
    atol,rtol=((0.,0.) if exact else (0.001,0.002) if actual.dtype==torch.float16 else (0.008,0.016))
    a,b=actual.float(),expected.float()
    torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
    err=(a-b).abs()
    return dict(atol=atol,rtol=rtol,max_abs=err.max().item(),mean_abs=err.mean().item(),
                different=int((a!=b).sum()),elements=a.numel())
