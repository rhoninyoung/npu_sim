"""Data-only SSA and placement passes shared by the exporter and the AOT verifier."""
from collections import Counter
from copy import deepcopy
from .isa import require
from .kernels import Buffer, Task, infer


def check_ir(g):
    require(g["dtype"] in ("fp16","bf16") and g["inputs"] and g["outputs"],"graph signature")
    shapes={}
    def define(v):
        name=v["name"]
        require(type(name) is str and name.isidentifier() and name not in shapes,"duplicate or malformed SSA definition")
        b=Buffer(tuple(v["shape"]),0)
        shapes[name]=b.shape
        return b.shape
    for x in g["inputs"]:
        define(x)
        require(x["kind"] in ("input","constant"),"input kind")
    for n in g["nodes"]:
        require(all(arg in shapes for arg in n["args"]),"undefined value")
        s=infer(n["op"],[shapes[arg] for arg in n["args"]],n["attrs"])
        require(s==define(n),f'{n["name"]} shape does not match inferred shape {s}')
    require(all(name in shapes for name in g["outputs"]),"unknown output")
    return shapes


def optimize(graph):
    """Fuse only private intermediates. Preserve explicit round points in the emitter."""
    shapes=check_ir(graph)
    g=deepcopy(graph)
    uses=Counter([a for n in g["nodes"] for a in n["args"]]+g["outputs"])
    nodes={}
    transformations=[]
    for n in g["nodes"]:
        args=n["args"]
        op=n["op"]
        for i,x in enumerate(args):
            if uses[x]!=1 or x not in nodes:
                continue
            parent=nodes[x]
            p=parent["op"]
            fused=None
            if op=="add" and p=="mm" and i==0 and shapes[args[1]] in ((shapes[x][-1],),(1,shapes[x][-1])):
                fused="mm_bias"
            elif op=="relu" and p in ("mm","mm_bias","linear"):
                fused=p+"_relu"
            elif op=="silu" and p in ("mm_bias","linear"):
                # Leave silu as a separate node if it can form SwiGLU instead.
                if not any(m["op"]=="mul" and n["name"] in m["args"] for m in g["nodes"]):
                    fused=p+"_silu"
            elif op=="mul" and p=="silu" and shapes[x]==shapes[args[1-i]]:
                fused="swiglu"
            elif op=="mm" and i==1 and p=="transpose":
                fused="linear"
            if fused:
                newargs=parent["args"]+[z for j,z in enumerate(args) if j!=i]
                if op=="mm":
                    newargs=args[:1]+parent["args"]
                n.update(op=fused,args=newargs,attrs={})
                del nodes[x]
                transformations.append(dict(producer=x,consumer=n["name"],before=[p,op],after=fused))
                break
        nodes[n["name"]]=n
    live=set(g["outputs"])
    for n in reversed(list(nodes.values())):
        if n["name"] in live:
            live.update(n["args"])
    g["nodes"]=[n for name,n in nodes.items() if name in live]
    check_ir(g)
    return g,transformations


def place(g):
    """All inputs resident before launch 0. No same-launch input/output overlap."""
    shapes=check_ir(g)
    end={name:-1 for name in shapes}
    for i,n in enumerate(g["nodes"]):
        for name in n["args"]:
            end[name]=i
    for name in g["outputs"]:
        end[name]=len(g["nodes"])
    live={}
    layout={}
    high=total=0
    for i,v in [(-1,x) for x in g["inputs"]]+list(enumerate(g["nodes"])):
        name=v["name"]
        b=Buffer(shapes[name],0)
        base=0
        for start,stop in sorted((q.base,q.base+q.size) for key,q in live.items() if end[key]>=i):
            if base+b.size<=start:
                break
            base=stop
        live[name]=Buffer(shapes[name],base)
        high=max(high,base+b.size)
        total+=b.size
        layout[name]=dict(base=base,blocks=b.size,first=i,last=max(i,end[name]))
    return dict(tensors=layout,blocks=high,bytes=high*512,without_reuse=total*512)


def tasks(g,layout):
    shapes=check_ir(g)
    buffers={k:Buffer(shape,layout["tensors"][k]["base"]) for k,shape in shapes.items()}
    return [Task(n["op"],tuple(buffers[a] for a in n["args"]),buffers[n["name"]],n["attrs"])
            for n in g["nodes"]]


def fuse_attention(graph):
    """Form a bounded register-resident score kernel only across private edges."""
    check_ir(graph)
    g=deepcopy(graph)
    uses=Counter([a for n in g["nodes"] for a in n["args"]]+g["outputs"])
    nodes={}
    changes=[]
    for n in g["nodes"]:
        nodes[n["name"]]=n
        if n["op"]!="softmax" or n["shape"][1]>128:
            continue
        p=nodes.get(n["args"][0])
        if not p or p["op"]!="scale" or uses[p["name"]]!=1:
            continue
        x=nodes.get(p["args"][0])
        if not x or x["op"]!="linear" or len(x["args"])!=2 or uses[x["name"]]!=1:
            continue
        changes.append(dict(producer=[x["name"],p["name"]],consumer=n["name"],
                            before=["linear","scale","softmax"],after="score_softmax"))
        n.update(op="score_softmax",args=x["args"],attrs=p["attrs"])
        del nodes[p["name"]],nodes[x["name"]]
    g["nodes"]=list(nodes.values())
    check_ir(g)
    return g,changes
