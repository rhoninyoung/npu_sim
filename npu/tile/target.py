"""AOT schedule selection for the reduced-capacity, pipelined RTL target."""
import hashlib
from .cycles import simulate
from ..isa import require,pack
from ..kernels import Plan,generate
from ..oplab.gate import NumericGate


def choose(task,base,blocks,streaming=False):
    require(task.op=="mm" and task.output.rows%16==task.output.cols%16==0,
            "blocking-gemm requires mm with whole output tiles")
    require(blocks<=512,"blocking-gemm Shared capacity")
    families=base.get("dtypes",[])
    gate=NumericGate(task,families[0] if len(families)==1 else None)
    plans=[Plan(**r["plan"]) for r in base["trials"]]
    if task.output.m>=2 and task.output.n>=2:
        plans.extend(Plan(w,2,2,order,True,s) for order in ("row","column","snake","grid")
                     for w in (2,3,4) for s in (1,2,3,4))
    seen=set()
    rows=[]
    def submit(plan,p,rotation=None):
        # Current top has 256 ROM words per core, 64 SPM blocks per core.
        # The mm emitter uses local blocks 0..3 and 8..11.
        if any(len(c)>256 for c in p):
            return
        digest=hashlib.sha256(b"".join(pack(c) for c in p)).hexdigest()
        if digest in seen:
            return
        seen.add(digest)
        task.check(p)
        proof=gate(p)
        _,cost=simulate(p,16,blocks)
        rows.append(dict(id=len(rows),plan=vars(plan),program_sha256=digest,admission=proof,**cost))
        if rotation is not None:
            rows[-1]["rotation"]=rotation
    for plan in plans:
        submit(plan,generate(task,plan))
    if streaming and task.output.m%2==task.output.n%2==0:
        from .stream import generate_stream
        for order in ("row","column","snake","grid"):
            for w in (2,3,4):
                plan=Plan(w,2,2,order,True,4)
                for rotation in range(4):
                    submit(plan,generate_stream(task,plan,rotation),rotation)
    if not rows:
        # Narrow dimensions with long K sometimes fit only a 1x3 or 3x1
        # panel. Limit this extra search to cases rejected by the fast path.
        for mr in range(1,5):
            for nr in range(1,5):
                if mr*nr<=8 and mr<=task.output.m and nr<=task.output.n:
                    for order in ("row","column","grid"):
                        plan=Plan(4,mr,nr,order,True,min(mr*nr,4))
                        submit(plan,generate(task,plan))
    require(rows,"no candidate fits blocking-gemm ROM")
    selected=min(rows,key=lambda x:(x["cycles"],x["data"],x["conflicts"],x["id"]))
    return dict(target="streaming-gemm" if streaming else "blocking-gemm",unit="predicted RTL edges",measurement="UNMEASURED",
                trials=rows,winner=selected["id"])
