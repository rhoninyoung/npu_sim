"""Generative schedule proposals, executable counterexamples, and cost-based selection."""
from dataclasses import asdict,replace
import hashlib
from .isa import pack, require
from .kernels import generate, Plan, MATRIX, REDUCE
from .sim.replay import estimate, Profile
from .oplab.gate import NumericGate


def key(row):
    return (row["cycles"],row["bytes"],row["byte_hops"],row["dynamic"],row["id"])


def summarize(info):
    return {k:info[k] for k in ("cycles","bytes","transactions","dynamic","byte_hops","wait_cycles","critical_core")}


def search(task, check=None, profile=Profile(), *, dtype=None):
    """Always test the exact candidate ROM before pricing. Additional checks can only narrow eligibility."""
    numeric=NumericGate(task,dtype)
    rows,seen=[],set()
    def submit(plan,stage,why):
        try:
            p=generate(task,plan)
        except ValueError as exc:
            if str(exc)!="ROM overflow":
                raise
            return
        digest=hashlib.sha256(b"".join(pack(c) for c in p)).hexdigest()
        if digest in seen:
            return
        seen.add(digest)
        report=task.check(p)
        gate=numeric(p)
        proof=check(p) if check else gate
        require(proof and gate["status"]=="PASS","candidate not admitted")
        info=estimate(p,profile)
        rows.append(dict(id=len(rows),phase=stage,reason=why,plan=asdict(plan),program_sha256=digest,
                         active_cores=sum(c["static"]>1 for c in report["cores"]),
                         proof=proof,admission=gate,**summarize(info)))
    submit(Plan(),0,"serial control")
    for w in (2,4):
        submit(Plan(window=w,stores=w,resident=True),1,"hide DMA latency and retain live inputs")
    if task.op in MATRIX:
        for mr,nr in ((1,2),(2,1),(2,2),(4,2),(2,4),(1,4),(4,1)):
            if task.output.m>=mr and task.output.n>=nr:
                submit(Plan(4,mr,nr,"row",True,4),1,"reuse A/B and batch writeback")
    require(rows,"no plan fits the static ROM limit")
    seed=min(rows,key=key)
    parent=Plan(**seed["plan"])
    for order in ("column","snake","grid"):
        submit(replace(parent,order=order),2,"remap winner to alternate Mesh endpoints")
    winner=Plan(**min(rows,key=key)["plan"])
    for win in (1,2,3,4):
        submit(replace(winner,window=win),3,"challenge token pressure of remapped plan")
    if task.op in REDUCE:
        submit(replace(winner,resident=False),3,"ablate VLM residence")
    return dict(status="ANALYTICAL_ESTIMATE",measurement="UNMEASURED",profile=asdict(profile),
                criterion=["cycles","bytes","byte_hops","dynamic","id"],
                numerical_gate="C_MODEL_AND_ORACLE",dtypes=numeric.dtypes,
                winner=min(rows,key=key)["id"],trials=rows)
