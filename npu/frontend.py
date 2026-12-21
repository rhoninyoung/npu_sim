"""Strict torch.export → typed static NPU SSA. Unsupported ATen variants are errors."""
import torch
from torch.fx import Node
from .isa import require
from .ir import check_ir
from .oracle import NAMES

SIMPLE={"aten."+op+".default":op for op in
        ("relu","silu","exp","rsqrt","reciprocal","neg","sigmoid","tanh","maximum","minimum","mm")}
SIMPLE.update({"aten.matmul.default":"mm","aten.clone.default":"copy","aten.contiguous.default":"copy",
               "aten.t.default":"transpose","aten.numpy_T.default":"transpose"})
BINARY={f"aten.{op}.{kind}":op for op in ("add","mul","sub") for kind in ("Tensor","Scalar")}
REDUCE={"aten.mean.dim":"mean","aten.sum.dim_IntList":"sum","aten.amax.default":"amax"}


def lower(n):
    key=str(n.target)
    a=n.args
    kw=n.kwargs
    def arg(i,name,default=None):
        return a[i] if i<len(a) else kw.get(name,default)
    def last(dim):
        return dim in (-1,1) and len(a[0].meta["val"].shape)==2
    if key in SIMPLE:
        require(not (set(kw)-{"memory_format"}),"unknown keyword")
        return SIMPLE[key],list(a),{}
    if key in BINARY:
        op=BINARY[key]
        require(arg(2,"alpha",1)==1,"alpha != 1")
        if isinstance(a[1],Node):
            return op,list(a[:2]),{}
        require(type(a[1]) in (float,int),"invalid scalar")
        if op=="mul":
            return "scale",[a[0]],{"value":a[1]}
        # The exported CPU add/sub reference rounds a scalar to tensor dtype.
        # Preserving this rounding matters when the sum cancels.
        scalar=torch.tensor(a[1],dtype=a[0].meta["val"].dtype).item()
        return "offset",[a[0]],{"value":-scalar if op=="sub" else scalar}
    if key=="aten.linear.default":
        return "linear",[x for x in (*a[:2],arg(2,"bias")) if x is not None],{}
    if key in ("aten.transpose.int","aten.permute.default"):
        dims=a[1:3] if key=="aten.transpose.int" else a[1]
        require(all(i in (-2,-1,0,1) for i in dims) and
                (set(i%2 for i in dims)=={0,1} if key=="aten.transpose.int" else [i%2 for i in dims]==[1,0]),"permutation")
        return "transpose",[a[0]],{}
    if key=="aten.gelu.default":
        require(arg(1,"approximate","none")=="tanh","only GELU approximate=tanh")
        return "gelu_tanh",[a[0]],{}
    if key in ("aten.softmax.int","aten._softmax.default"):
        require(last(arg(1,"dim")) and arg(2,"dtype") in (None,False,a[0].meta["val"].dtype),"softmax dim/dtype")
        return "softmax",[a[0]],{}
    if key in REDUCE:
        dims=arg(1,"dim")
        require(isinstance(dims,(list,tuple)) and len(dims)==1 and last(dims[0]) and arg(2,"keepdim",False)
                and kw.get("dtype") in (None,a[0].meta["val"].dtype),"requires last axis with keepdim")
        return REDUCE[key],[a[0]],{}
    if key in ("aten.rms_norm.default","aten.layer_norm.default"):
        rms=key=="aten.rms_norm.default"
        shape=arg(1,"normalized_shape")
        require(tuple(shape)==(a[0].meta["val"].shape[-1],),"normalized shape")
        weight=arg(2,"weight")
        bias=None if rms else arg(3,"bias")
        require(bias is None or weight is not None,"LayerNorm bias without weight")
        eps=arg(3 if rms else 4,"eps",None if rms else 1e-5)
        if eps is None:
            # torch uses the opmath type for half and bfloat16 on this path.
            eps=torch.finfo(torch.float32).eps
        return "rms_norm" if rms else "layer_norm",[x for x in (a[0],weight,bias) if x is not None],{"eps":eps}
    raise ValueError("no lowering")


def capture(ep):
    require(isinstance(ep,torch.export.ExportedProgram),"expected torch.export.ExportedProgram")
    require(not ep.range_constraints,"dynamic shape constraints unsupported")
    sig=ep.graph_signature
    require(all(x.kind.name=="USER_OUTPUT" for x in sig.output_specs),"mutation or state output")
    specs={x.arg.name:x for x in sig.input_specs}
    g=dict(inputs=[],nodes=[],outputs=[],dtype=None)
    constants={}
    for n in ep.graph.nodes:
        if n.op=="output":
            out=n.args[0]
            require(isinstance(out,(tuple,list)) and all(isinstance(x,Node) for x in out),"tensor outputs only")
            g["outputs"]=[x.name for x in out]
            continue
        v=n.meta.get("val")
        require(isinstance(v,torch.Tensor) and v.dtype in NAMES,f"{n.name} must be an FP16/BF16 tensor")
        require(1<=v.ndim<=2 and all(type(x) is int and x>0 for x in v.shape), f"{n.name} requires static rank 1 or 2")
        g["dtype"]=g["dtype"] or NAMES[v.dtype]
        require(g["dtype"]==NAMES[v.dtype],"mixed launch dtype")
        item=dict(name=n.name,shape=list(v.shape))
        if n.op=="placeholder":
            spec=specs[n.name]
            k=spec.kind.name
            require(k in ("PARAMETER","BUFFER","CONSTANT_TENSOR","USER_INPUT"),f"unsupported input {k}")
            if k!="USER_INPUT":
                bank=ep.state_dict if spec.target in ep.state_dict else ep.constants
                data=bank[spec.target].detach().cpu().contiguous()
                require(data.shape==v.shape and data.dtype==v.dtype,"constant metadata")
                constants[n.name]=data
            g["inputs"].append(dict(**item,kind="input" if k=="USER_INPUT" else "constant"))
        else:
            require(n.op=="call_function",f"node kind {n.op}")
            try:
                op,operands,attrs=lower(n)
                require(all(isinstance(x,Node) for x in operands),"tensor operands")
                g["nodes"].append(dict(**item,op=op,args=[x.name for x in operands],attrs=attrs,aten=str(n.target)))
            except (IndexError,TypeError,ValueError) as exc:
                raise ValueError(f"{n.name} {n.target}: {exc}") from exc
    check_ir(g)
    return g,constants
