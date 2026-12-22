"""Tile code generation. The only executable target is NPU binary."""
from dataclasses import dataclass
from math import isfinite
from .isa import encode, fbits, require
from .machine import verify


@dataclass(frozen=True)
class Buffer:
    shape: tuple
    base: int

    def __post_init__(self):
        require(1 <= len(self.shape) <= 2 and all(type(x) is int and x>0 for x in self.shape), "rank/extent")
        require(type(self.base) is int and 0 <= self.base and self.base+self.size <= 65536, "SPM overflow")

    @property
    def rows(self):
        return self.shape[0] if len(self.shape)==2 else 1

    @property
    def cols(self):
        return self.shape[-1]

    @property
    def m(self):
        return (self.rows+15)//16

    @property
    def n(self):
        return (self.cols+15)//16

    @property
    def size(self):
        return self.m*self.n

    def blocks(self):
        return range(self.base,self.base+self.size)

    def at(self,i,j):
        require(0<=i<self.m and 0<=j<self.n,"tile index")
        return self.base+i*self.n+j

    def tail(self,j):
        return min(16,self.cols-16*j)


BINARY = {"add":"VADD","mul":"VMUL","sub":"VSUB","minimum":"VMIN","maximum":"VMAX"}
UNARY = {"relu","silu","exp","rsqrt","reciprocal","neg","sigmoid","tanh","gelu_tanh"}
REDUCE = {"softmax","rms_norm","layer_norm","sum","mean","amax"}
MATRIX = {"mm","linear","mm_bias","mm_relu","linear_relu","mm_bias_relu","mm_bias_silu","linear_silu"}


def infer(op, shapes, attrs):
    require(shapes and all(1<=len(s)<=2 for s in shapes),"ranks")
    s=shapes[0]
    allowed = {"value"} if op in ("scale","offset","score_softmax") else {"eps"} if op in ("rms_norm","layer_norm") else set()
    require(set(attrs)==allowed and all(type(x) in (float,int) and isfinite(x) for x in attrs.values()),"attributes")
    if op=="score_softmax":
        require(len(shapes)==2 and len(s)==len(shapes[1])==2 and s[1]==shapes[1][1]
                and shapes[1][0]<=128,"score tile budget")
        return (s[0],shapes[1][0])
    if op in MATRIX:
        trans=op.startswith("linear")
        require(len(shapes) in ((2,3) if trans else (3,) if "bias" in op else (2,)), "matrix arity")
        b=shapes[1]
        require(len(s)==len(b)==2 and s[1]==b[int(trans)],"matmul dimensions")
        result=(s[0], b[int(not trans)])
        if len(shapes)==3:
            require(shapes[2] in ((result[-1],),(1,result[-1])),"bias shape")
        return result
    if op in BINARY or op=="swiglu":
        require(len(shapes)==2 and (s==shapes[1] or
                (len(s)==2 and shapes[1] in ((s[1],),(1,s[1]),(s[0],1)))),"binary broadcast")
    elif op in UNARY or op in ("transpose","scale","offset","copy"):
        require(len(shapes)==1,"unary arity")
        if op=="transpose":
            require(len(s)==2,"transpose rank")
            return s[::-1]
    elif op in REDUCE:
        require(len(s)==2,"row reduction rank")
        if op in ("rms_norm","layer_norm"):
            require(1<=len(shapes)<=(2 if op=="rms_norm" else 3) and attrs['eps']>0
                    and all(x==(s[-1],) for x in shapes[1:]),"normalization shape")
        else:
            require(len(shapes)==1,"reduction arity")
        if op in ("sum","mean","amax"):
            return (s[0],1)
    else:
        raise ValueError(f"unsupported kernel {op}")
    return s


@dataclass(frozen=True)
class Task:
    op: str
    inputs: tuple
    output: Buffer
    attrs: dict

    def __post_init__(self):
        require(infer(self.op,[x.shape for x in self.inputs],self.attrs)==self.output.shape,"output shape")
        require(self.readable.isdisjoint(self.output.blocks()),"aliased output")

    @property
    def readable(self):
        return set().union(*(x.blocks() for x in self.inputs))

    @property
    def blocks(self):
        return max(x.base+x.size for x in (*self.inputs,self.output))

    def check(self, programs):
        from .panel.isa import collective, program
        if collective(programs):
            require(programs == program(self), "collective shape or placement mismatch")
        w=set(self.output.blocks())
        return verify(programs,self.blocks,self.readable,w,w)


def standalone(op, shapes, **attrs):
    bufs=[]
    for s in shapes:
        bufs.append(Buffer(tuple(s),sum(x.size for x in bufs)))
    return Task(op,tuple(bufs),Buffer(infer(op,[x.shape for x in bufs],attrs),sum(x.size for x in bufs)),attrs)


@dataclass(frozen=True)
class Plan:
    window: int=1
    mr: int=1
    nr: int=1
    order: str="row"
    resident: bool=False
    stores: int=1
    collective: bool=False

    def __post_init__(self):
        require(type(self.collective) is bool, "collective flag")
        require(1<=self.window<=4 and 1<=self.stores<=4 and 1<=self.mr<=4 and 1<=self.nr<=4
                and self.mr*self.nr<=8 and self.order in ("row","column","snake","grid"),"invalid plan")

    def owner(self,i,j,m,n):
        if self.order=="grid":
            return 4*(i%4)+j%4
        if self.order=="column":
            return (j*m+i)%16
        q=(i*n+j)%16
        return q^3 if self.order=="snake" and q//4%2 else q


class Asm:
    def __init__(self, plan):
        self.words=[]
        self.plan=plan

    def __call__(self,name,*args):
        self.words.append(encode(name,*args))
        require(len(self.words)<=65536,"ROM overflow")

    def fill(self,v,x):
        self("VFIL",v,fbits(x))

    def loads(self,events):
        # event=(shared, logical tag). Ring entries are reusable after LDS snapshots.
        width=self.plan.window
        def prefetch(q):
            self("TDMA_LD",q%width,q%width,events[q][0])
        for q in range(min(width,len(events))):
            prefetch(q)
        for q,(_,tag) in enumerate(events):
            self("WAIT",q%width)
            yield tag,q%width
            if q+width<len(events):
                prefetch(q+width)

    def load(self, v, shared, token=0):
        self("TDMA_LD",token,token,shared)
        self("WAIT",token)
        self("LDS",v,token)

    def store(self,v,dst,i,j,q=0):
        # Keep invariant even after bias, exp or 0*Inf on padded lanes.
        if dst.tail(j)<16:
            self("VZERO_TAIL",v,v,dst.tail(j))
        if dst.rows-16*i<16:
            self("VTRANS",v,v)
            self("VZERO_TAIL",v,v,dst.rows-16*i)
            self("VTRANS",v,v)
        self("VST",v,8+q)
        self("TDMA_ST",q,8+q,dst.at(i,j))

    def activation(self,op,v):
        if op=="relu":
            # ATen preserves -0 while mapping strict negatives to +0.
            # Clamp -inf first, then exploit x - (+0) for signed zero.
            self.fill(11,-1.)
            self("VMAX",v,v,11)
            self.fill(12,0.)
            self("VADD",11,v,12)
            self("VMIN",11,11,12)
            self("VSUB",v,v,11)
        elif op in ("silu","sigmoid"):
            # Both exponents are nonpositive. 1/(1+exp(-x)) would flush
            # representable negative-tail BF16 results when exp(-x) overflows.
            self.fill(10,0.)
            self("VMIN",11,v,10)
            self("VSUB",12,10,v)
            self("VMIN",12,12,10)
            self("VEXP",11,11)
            self("VEXP",12,12)
            self("VADD",12,11,12)
            self("VRCP",12,12)
            if op=="silu":
                self("VMUL",11,11,v)
            self("VMUL",v,11,12)
        elif op in ("tanh","gelu_tanh"):
            if op=="gelu_tanh":
                self("VMUL",10,v,v)
                self.fill(11,0.044715)
                self("VMUL",10,10,11)
                self.fill(11,1.)
                self("VADD",10,10,11)
                self("VMUL",10,10,v)
                self.fill(11,-1.5957691216057308)
                self("VMUL",12,10,11)
            else:
                self.fill(12,-2.)
                self("VMUL",12,v,12)
            self("VEXP",12,12)
            self.fill(13,1.)
            self("VADD",12,12,13)
            self("VRCP",12,12)
            if op=="tanh":
                self("VADD",12,12,12)
                self("VSUB",12,12,13)
                # Clamp cancellation near zero. For |z| <= 1, |z|/(1+z²)
                # <= tanh(|z|) <= |z|. Clip first to keep infinities safe.
                self.fill(10,-1.)
                self("VMAX",10,10,v)
                self("VMIN",10,10,13)
                self("VMUL",11,10,10)
                self("VADD",11,11,13)
                self("VRCP",11,11)
                self("VMUL",11,11,10)
                self("VMIN",14,10,11)
                self("VMAX",15,10,11)
                self("VMAX",12,12,14)
                self("VMIN",v,12,15)
            else:
                self("VMUL",v,v,12)
        elif op=="neg":
            self.fill(12,-1.)
            self("VMUL",v,v,12)
        else:
            self({"exp":"VEXP","rsqrt":"VRSQRT","reciprocal":"VRCP"}[op],v,v)


def matrix(a,t,rs,cs):
    x,w=t.inputs[:2]
    trans=t.op.startswith("linear")
    events=[]
    for k in range(x.n):
        events.extend((x.at(i,k),(k,r)) for r,i in enumerate(rs))
        events.extend(((w.at(j,k) if trans else w.at(k,j)),(k,len(rs)+c)) for c,j in enumerate(cs))
    for (k,v),loc in a.loads(events):
        a("LDS",v,loc)
        if v>=len(rs):
            if trans:
                a("VTRANS",v,v)
            for r in range(len(rs)):
                a("MMA" if k else "MMA.Z",r*len(cs)+v-len(rs),r,v)
    if len(t.inputs)==3:
        for c,j in enumerate(cs):
            a.load(c,t.inputs[2].at(0,j))
            a("VROW",c,c)
    outputs=[(i,j,c) for i in rs for c,j in enumerate(cs)]
    for pos,(i,j,c) in enumerate(outputs):
        q=pos%a.plan.stores
        if t.op in ("mm","linear") and len(t.inputs)==2 and t.output.tail(j)==16 and t.output.rows-16*i>=16:
            a("STS",pos,8+q)
            a("TDMA_ST",q,8+q,t.output.at(i,j))
        else:
            a("ACC2V",8,pos)
            if not trans and len(t.inputs)==3:
                a("VROUND",8,8)
            if len(t.inputs)==3:
                a("VADD",8,8,c)
            if t.op.endswith(("_relu","_silu")):
                a("VROUND",8,8)
                a.activation(t.op.split("_")[-1],8)
            a.store(8,t.output,i,j,q)
        if q+1==a.plan.stores or pos+1==len(outputs):
            for token in range(q+1):
                a("WAIT",token)


def element(a,t,indices):
    events=[]
    for p,(i,j) in enumerate(indices):
        for v,b in enumerate(t.inputs):
            events.append((b.at(0 if b.rows==1 else i,0 if b.cols==1 else j),(p,v)))
    for (p,v),loc in a.loads(events):
        a("LDS",p*2+v,loc)
    for p,(i,j) in enumerate(indices):
        x=p*2
        if len(t.inputs)==2:
            b=t.inputs[1]
            if b.rows==1 and t.output.rows!=1:
                a("VROW",x+1,x+1)
            if b.cols==1 and t.output.cols!=1:
                a("VCOL",x+1,x+1)
        if t.op=="swiglu":
            a.activation("silu",x)
            a("VROUND",x,x)
            a("VMUL",x,x,x+1)
        elif t.op in BINARY:
            a(BINARY[t.op],x,x,x+1)
        elif t.op in ("scale","offset"):
            a.fill(12,t.attrs["value"])
            a("VMUL" if t.op=="scale" else "VADD",x,x,12)
        elif t.op=="transpose":
            a("VTRANS",x,x)
            i,j=j,i
        elif t.op!="copy":
            a.activation(t.op,x)
        a.store(x,t.output,i,j,p)
    for p in range(len(indices)):
        a("WAIT",p)


def reduce_rows(a,t,i):
    x=t.inputs[0]
    # Cache the complete input row in VLM or local SPM. No narrow spills of FP32 intermediates.
    resident=a.plan.resident and x.n<=8
    require(x.n<=16368,"row exceeds Core SPM")
    for j in range(min(a.plan.window,x.n)):
        a("TDMA_LD",j,16+j,x.at(i,j))
    for j in range(x.n):
        token=j%a.plan.window
        a("WAIT",token)
        if j+a.plan.window<x.n:
            nxt=j+a.plan.window
            a("TDMA_LD",token,16+nxt,x.at(i,nxt))
        if resident:
            a("LDS",j,16+j)

    def tile(j):
        if resident:
            return j
        a("LDS",8,16+j)
        return 8

    if t.op=="rms_norm":
        # Keep max(|x/s|) <= 2**32 so BF16 inputs can be squared and
        # accumulated in FP32. For ordinary data s=1 exactly.
        a.fill(14,0.)
        for j in range(x.n):
            v=tile(j)
            a("VSUB",10,14,v)
            a("VMAX",10,10,v)
            a("VRMAX",10 if j else 13,10,x.tail(j))
            if j:
                a("VMAX",13,13,10)
        a.fill(14,2.**-32)
        a("VMUL",13,13,14)
        a.fill(14,1.)
        a("VMAX",13,13,14)
        a("VRCP",13,13)
    if t.op=="layer_norm":
        # Center around the first valid column before averaging. This keeps
        # constant rows exactly zero even when 1/width is inexact in FP32.
        a("VCOL",13,tile(0))

    def centered(j):
        v=tile(j)
        if t.op=="layer_norm":
            a("VSUB",9,v,13)
            return 9
        if t.op=="rms_norm":
            a("VMUL",9,v,13)
            return 9
        return v

    def reduce(dst,mode):
        for j in range(x.n):
            v=centered(j)
            if mode=="variance":
                a("VSUB",9,v,11)
                v=9
            if mode in ("square","variance"):
                a("VMUL",9,v,v)
                v=9
            if mode=="exp":
                a("VSUB",9,v,11)
                v=v if resident else 9
                a("VEXP",v,9)
            a("VRMAX" if mode=="max" else "VRSUM",10 if j else dst,v,x.tail(j))
            if j:
                a("VMAX" if mode=="max" else "VADD",dst,dst,10)
        if mode in ("mean","square","variance"):
            a.fill(10,1./x.cols)
            a("VMUL",dst,dst,10)

    if t.op in ("mean","sum","amax"):
        reduce(11,"max" if t.op=="amax" else t.op)
        a.store(11,t.output,i,0)
        a("WAIT",0)
        return
    if t.op=="softmax":
        reduce(11,"max")
        reduce(12,"exp")
        a("VRCP",12,12)
    else:
        if t.op=="layer_norm":
            reduce(11,"mean")
        reduce(12,"variance" if t.op=="layer_norm" else "square")
        a.fill(10,t.attrs["eps"])
        if t.op=="rms_norm":
            a("VMUL",10,10,13)
            a("VMUL",10,10,13)
        a("VADD",12,12,10)
        a("VRSQRT",12,12)
    for j in range(x.n):
        v=centered(j)
        if t.op=="layer_norm" or (t.op=="softmax" and not resident):
            a("VSUB",9,v,11)
            v=9
        if t.op=="softmax" and not resident:
            a("VEXP",9,v)
        a("VMUL",9,v,12)
        for p,b in enumerate(t.inputs[1:]):
            a.load(10,b.at(0,j))
            a("VROW",10,10)
            a("VADD" if p else "VMUL",9,9,10)
        q=j%a.plan.stores if len(t.inputs)==1 else 0
        a.store(9,t.output,i,j,q)
        if len(t.inputs)>1 or q+1==a.plan.stores or j+1==x.n:
            for token in range(q+1):
                a("WAIT",token)


def score_softmax(a,t,i):
    """Fuse QK^T, dtype round, scalar scale, dtype round and row softmax.

    Each core owns complete rows. Keep all score tiles in ACC, then VLM.
    This saves two intermediate Shared tensors but limits parallelism for M=1.
    """
    q,k=t.inputs
    y=t.output
    events=[]
    for d in range(q.n):
        events.append((q.at(i,d),(d,-1)))
        events.extend((k.at(j,d),(d,j)) for j in range(y.n))
    for (d,j),loc in a.loads(events):
        if j<0:
            a("LDS",8,loc)
        else:
            a("LDS",9,loc)
            a("VTRANS",9,9)
            a("MMA" if d else "MMA.Z",j,8,9)
    a.fill(8,t.attrs["value"])
    for j in range(y.n):
        a("ACC2V",j,j)
        a("VROUND",j,j)
        a("VMUL",j,j,8)
        a("VROUND",j,j)
        a("VRMAX",10 if j else 11,j,y.tail(j))
        if j:
            a("VMAX",11,11,10)
    for j in range(y.n):
        a("VSUB",j,j,11)
        a("VEXP",j,j)
        a("VRSUM",10 if j else 12,j,y.tail(j))
        if j:
            a("VADD",12,12,10)
    a("VRCP",12,12)
    for j in range(y.n):
        a("VMUL",j,j,12)
        token=j%a.plan.stores
        a.store(j,y,i,j,token)
        if token+1==a.plan.stores or j+1==y.n:
            for u in range(token+1):
                a("WAIT",u)


def generate(t, plan=None):
    from .panel.isa import eligible, program
    if plan is None:
        plan=Plan(collective=eligible(t))
    if plan.collective:
        require(plan==Plan(collective=True), "collective has no scalar scheduling knobs")
        return program(t)
    cores=[Asm(plan) for _ in range(16)]
    x=t.inputs[0]
    if t.op in MATRIX:
        y=t.output
        m,n=(y.m+plan.mr-1)//plan.mr,(y.n+plan.nr-1)//plan.nr
        for i in range(m):
            for j in range(n):
                matrix(cores[plan.owner(i,j,m,n)],t,
                       range(i*plan.mr,min((i+1)*plan.mr,y.m)),
                       range(j*plan.nr,min((j+1)*plan.nr,y.n)))
    elif t.op=="score_softmax":
        for i in range(x.m):
            score_softmax(cores[plan.owner(i,0,x.m,1)],t,i)
    elif t.op in REDUCE:
        for i in range(x.m):
            reduce_rows(cores[plan.owner(i,0,x.m,1)],t,i)
    else:
        groups=[[] for _ in cores]
        for i in range(x.m):
            for j in range(x.n):
                groups[plan.owner(i,j,x.m,x.n)].append((i,j))
        for core,group in zip(cores,groups):
            for q in range(0,len(group),plan.stores):
                element(core,t,group[q:q+plan.stores])
    for a in cores:
        a("EXIT")
    return [a.words for a in cores]
