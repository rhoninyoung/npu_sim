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


def rerank_matrix(task,rows):
    """Only price previously admitted, supported ROMs on the XY clock model."""
    from .tile.cycles import simulate
    from .oplab.gate import identity
    if task.op!="mm" or task.output.rows%16 or task.output.cols%16 or task.blocks>512:
        return None
    eligible=[]
    for row in rows:
        rom=generate(task,Plan(**row["plan"]))
        if max(map(len,rom))>256:
            continue
        admission=row["admission"]
        require(admission["status"]=="PASS" and admission["rom"]==identity(rom),
                "matrix rerank requires admission of this ROM")
        _,cost=simulate(rom,16,task.blocks)
        row["xy_cycles"]=cost["cycles"]
        eligible.append(row)
    if not eligible:
        return None
    ranked=sorted(eligible,key=key)
    winner=min(ranked,key=lambda r:(r["xy_cycles"],key(r)))
    pairs=[(a,b) for i,a in enumerate(ranked) for b in ranked[i+1:]
           if a["cycles"]!=b["cycles"] and a["xy_cycles"]!=b["xy_cycles"]]
    inversions=sum(a["xy_cycles"]>b["xy_cycles"] for a,b in pairs)
    return dict(winner=winner["id"],eligible=len(ranked),pairs=len(pairs),inversions=inversions,
                extra_cycles=ranked[0]["xy_cycles"]-winner["xy_cycles"])


def search(task, check=None, profile=Profile(), *, dtype=None, rank_matrix=True):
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
    # Keep proxy data intact for calibration. A hybrid-only benchmark can
    # explicitly request the original estimate-based selection.
    if rank_matrix and task.op=="mm" and min(task.output.m,task.output.n)>=2:
        for w in (3,4):
            submit(Plan(w,2,2,"column",True,4),4,"compare XY prefetch windows")
    xy=rerank_matrix(task,rows) if rank_matrix else None
    proxy=min(rows,key=key)["id"]
    return dict(status="ANALYTICAL_ESTIMATE",measurement="UNMEASURED",profile=asdict(profile),
                selection_model="XY_CLOCK_STEP" if xy else "ANALYTICAL_ESTIMATE",
                xy=xy,proxy_winner=proxy,
                criterion=(["xy_cycles"] if xy else [])+["cycles","bytes","byte_hops","dynamic","id"],
                numerical_gate="C_MODEL_AND_ORACLE",dtypes=numeric.dtypes,
                winner=xy["winner"] if xy else proxy,trials=rows)
