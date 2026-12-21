"""Multi-op graph fixtures and single-launch schedules for the operator lab.

Each step rounds its result to the launch dtype, including the intermediates
removed by fusion. Shared SPM scratch is reserved in the same places for every
variant so that all launch sequences start from an identical byte image.
"""
from functools import partial

import torch
import torch.nn.functional as F

from ..isa import require
from ..kernels import Asm, Buffer, Plan, Task, generate, infer
from ..machine import verify
from ..oracle import DTYPES, pack_tensor

EPS = 1.0e-5


def _sample(seed, *, name, dtype, inputs, output):
    """PyTorch reference on the actual quantized inputs, no target emulation."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    dt = DTYPES[dtype]
    args = []
    for p, buf in enumerate(inputs):
        val = torch.randn(buf.shape, generator=rng, dtype=torch.float32) * 0.375
        if name.startswith("residual_") and p == 2:
            val = 1.0 + 0.25 * val
        args.append(val.to(dt))
    if name.startswith("residual_"):
        # Include rows with exact cancellation, constant and near-constant data.
        x, skip, weight, *tail = args
        skip[0] = -x[0]
        x[1].fill_(0.375)
        skip[1].fill_(0.125)
        x[2].fill_(0.5)
        skip[2] *= 0.01
        summed = (x.float() + skip.float()).to(dt)
        if tail:
            y = F.layer_norm(summed.float(), weight.shape, weight.float(), tail[0].float(), EPS)
        else:
            y = F.rms_norm(summed.float(), weight.shape, weight.float(), EPS)
    else:
        x, w, bias = args
        mm = (x.float() @ w.float()).to(dt)
        z = (mm.float() + bias.float()).to(dt)
        y = F.gelu(z.float(), approximate="tanh")
    poison = b"\x00\x7e" if dtype == "fp16" else b"\xc0\x7f"
    image = bytearray(poison * ((output.base + output.size) * 256))
    for b, tensor in zip(inputs, args):
        image[b.base*512:(b.base+b.size)*512] = pack_tensor(tensor)
    return bytes(image), y.to(dt)


def _store_group(a, entries, y):
    """Snapshot up to four VLM tiles before joining their outstanding stores."""
    for p, (v, i, j) in enumerate(entries):
        q = p % a.plan.stores
        a.store(v, y, i, j, q)
        if q+1 == a.plan.stores or p+1 == len(entries):
            for token in range(q+1):
                a("WAIT", token)


def _parameter_cache(a, params):
    """Each participating core reads reusable gamma/beta once into Core SPM."""
    blocks = [p.at(0, j) for p in params for j in range(p.n)]
    for start in range(0, len(blocks), a.plan.window):
        group = blocks[start:start+a.plan.window]
        for token, shared in enumerate(group):
            a("TDMA_LD", token, 16+start+token, shared)
        for token in range(len(group)):
            a("WAIT", token)


def _norm_row(a, inputs, y, i):
    """Assign one complete 16-row strip to a core, including its reduction."""
    x, skip, *params = inputs
    layer = len(params) == 2
    require(1 <= x.n <= 8, "fused row requires at most eight VLM inputs")
    # V0..V7 retain the narrow-rounded sum, V8..V15 are scratch.
    reads = [(b.at(i, j), (j, p)) for j in range(x.n) for p,b in enumerate((x,skip))]
    for (j,p), local in a.loads(reads):
        if p == 0:
            a("LDS", j, local)
        else:
            a("LDS", 8, local)
            a("VADD", j, j, 8)
            a("VROUND", j, j)

    if not layer:
        # Scale squared inputs and epsilon together. s=1 for ordinary data.
        a.fill(14, 0.)
        for j in range(x.n):
            a("VSUB", 10, 14, j)
            a("VMAX", 10, 10, j)
            a("VRMAX", 10 if j else 13, 10, x.tail(j))
            if j:
                a("VMAX", 13, 13, 10)
        a.fill(14, 2.**-32)
        a("VMUL", 13, 13, 14)
        a.fill(14, 1.)
        a("VMAX", 13, 13, 14)
        a("VRCP", 13, 13)
        for j in range(x.n):
            a("VMUL", j, j, 13)
    else:
        # Subtract an actual column before computing the mean, so a constant
        # row remains exactly zero even when 1/D is inexact.
        a("VCOL", 13, 0)
        for j in range(x.n):
            a("VSUB", j, j, 13)
            a("VRSUM", 10 if j else 11, j, x.tail(j))
            if j:
                a("VADD", 11, 11, 10)
        a.fill(10, 1./x.cols)
        a("VMUL", 11, 11, 10)
        for j in range(x.n):
            a("VSUB", j, j, 11)

    for j in range(x.n):
        a("VMUL", 9, j, j)
        a("VRSUM", 10 if j else 12, 9, x.tail(j))
        if j:
            a("VADD", 12, 12, 10)
    a.fill(10, 1./x.cols)
    a("VMUL", 12, 12, 10)
    a.fill(10, EPS)
    if not layer:
        a("VMUL", 10, 10, 13)
        a("VMUL", 10, 10, 13)
    a("VADD", 12, 12, 10)
    a("VRSQRT", 12, 12)
    for j in range(x.n):
        a("VMUL", j, j, 12)

    if a.plan.resident:
        params_at = (((j,p), 16+p*x.n+j) for j in range(x.n) for p in range(len(params)))
    else:
        params_at = a.loads([(b.at(0,j), (j,p)) for j in range(x.n) for p,b in enumerate(params)])
    for (j,p), local in params_at:
        a("LDS", 8, local)
        a("VROW", 8, 8)
        a("VMUL" if p == 0 else "VADD", j, j, 8)
    _store_group(a, [(j,i,j) for j in range(x.n)], y)


def _mm_group(a, inputs, y, rows, cols):
    """One or more output tiles reuse panel operands across their K sweep."""
    x, w, bias = inputs
    m, n = len(rows), len(cols)
    require(m*n <= 8 and m+n <= 8, "ACC/VLM panel capacity")
    events = []
    for k in range(x.n):
        events.extend((x.at(i,k), (k,r)) for r,i in enumerate(rows))
        events.extend((w.at(k,j), (k,m+c)) for c,j in enumerate(cols))
    for (k,v), local in a.loads(events):
        a("LDS", v, local)
        if v >= m:
            for r in range(m):
                a("MMA" if k else "MMA.Z", r*n+v-m, r, v)
    for c, local in a.loads([(bias.at(0,j),c) for c,j in enumerate(cols)]):
        a("LDS", c, local)
        a("VROW", c, c)

    # Correctly rounded boundaries are MM -> add and add -> GELU. GELU uses
    # V10..V13 internally, so finish every tile into its store slot in turn.
    for r,i in enumerate(rows):
        for c,j in enumerate(cols):
            pos = r*n+c
            a("ACC2V", 8, pos)
            a("VROUND", 8, 8)
            a("VADD", 8, 8, c)
            a("VROUND", 8, 8)
            a.activation("gelu_tanh", 8)
            token = pos % a.plan.stores
            a.store(8, y, i, j, token)
            if token+1 == a.plan.stores or pos+1 == m*n:
                for q in range(token+1):
                    a("WAIT", q)


def _fuse(inputs, y, plan, norm):
    cores = [Asm(plan) for _ in range(16)]
    if norm:
        for i in range(y.m):
            a = cores[plan.owner(i,0,y.m,1)]
            if not a.words and plan.resident:
                _parameter_cache(a,inputs[2:])
            _norm_row(a, inputs, y, i)
    else:
        m, n = (y.m+plan.mr-1)//plan.mr, (y.n+plan.nr-1)//plan.nr
        for r in range(m):
            for c in range(n):
                rows = range(r*plan.mr, min((r+1)*plan.mr,y.m))
                cols = range(c*plan.nr, min((c+1)*plan.nr,y.n))
                _mm_group(cores[plan.owner(r,c,m,n)], inputs, y, rows, cols)
    for a in cores:
        a("EXIT")
    programs = [a.words for a in cores]
    read = set().union(*(b.blocks() for b in inputs))
    write = set(y.blocks())
    verify(programs, y.base+y.size, read, write, write)
    return programs


def _case(name, dtype, shapes, steps):
    bufs = []
    for shape in shapes:
        bufs.append(Buffer(shape, sum(x.size for x in bufs)))
    inputs = list(bufs)
    serial = []
    for step in steps:
        args = tuple(bufs[q] for q in step["args"])
        op, attrs = step["op"], step["attrs"]
        shape = infer(op, [b.shape for b in args], attrs)
        result = Buffer(shape, sum(x.size for x in bufs))
        task = Task(op,args,result,attrs)
        programs = generate(task,Plan())
        task.check(programs)
        serial.append(programs)
        bufs.append(result)
    y = bufs[-1]
    norm = name.startswith("residual_")
    plans = {"fused_scalar_dma": Plan()}
    if norm:
        plans.update(fused_prefetch4=Plan(window=4,stores=4),
                     fused_param_cache=Plan(window=4,stores=4,resident=True))
    else:
        plans.update(fused_m1n2=Plan(window=4,stores=2,nr=2),
                     fused_m2n1=Plan(window=4,stores=2,mr=2,order="column"),
                     fused_m2n2=Plan(window=4,stores=4,mr=2,nr=2,order="grid"))
    variants = {"serial": serial}
    for variant,plan in plans.items():
        variants[variant] = [_fuse(inputs,y,plan,norm)]
    return dict(name=name, dtype=dtype, shapes=list(shapes), steps=steps, variants=variants,
                inputs=inputs, output=y, intermediates=bufs[len(inputs):-1],
                sample=partial(_sample,name=name,dtype=dtype,inputs=inputs,output=y))


def cases():
    """All graph fixtures. Step i appends SSA result len(inputs)+i."""
    def step(op, *args, **attrs):
        return dict(op=op, args=list(args), attrs=attrs)
    for dtype in ("fp16", "bf16"):
        yield _case("residual_rms_norm",dtype,[(257,63),(257,63),(63,)],[
            step("add",0,1),step("rms_norm",3,2,eps=EPS)])
        yield _case("residual_layer_norm",dtype,[(257,63),(257,63),(63,),(63,)],[
            step("add",0,1),step("layer_norm",4,2,3,eps=EPS)])
        yield _case("mm_bias_gelu_tanh",dtype,[(113,63),(63,119),(119,)],[
            step("mm",0,1),step("add",3,2),step("gelu_tanh",4)])
