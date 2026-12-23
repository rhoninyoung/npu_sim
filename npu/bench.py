"""Reproducible AI-assisted kernel design loop. Keep the serial control even if it wins."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import torch
from .isa import ROOT, emit_programs, require, sha, write_json
from .runtime import Device, BUILD
from .oracle import DTYPES, judge, make_image, random_inputs, read_tensor, reference
from .kernels import generate, Plan, standalone
from .sim.replay import replay, DEFAULT_BINARY
from .tune import search, summarize
from .oplab.samples import ADMISSION_SEEDS, HOLDOUT_SEED

# Regular and odd shapes. All dimensions are logical before tail padding.
CASES={
    "square128":("mm","fp16",[(128,128)]*2,{}),
    "prefill":("mm_bias_relu","bf16",[(127,79),(79,113),(113,)],{}),
    "decode":("linear","bf16",[(1,257),(131,257)],{}),
    "swiglu":("swiglu","fp16",[(128,128)]*2,{}),
    "softmax":("softmax","fp16",[(247,95)],{}),
    "rms":("rms_norm","bf16",[(256,127),(127,)],dict(eps=1e-5)),
    "layer":("layer_norm","fp16",[(241,137),(137,),(137,)],dict(eps=1e-5)),
    "transpose":("transpose","bf16",[(127,255)],{}),
    "vector":("add","fp16",[(129,127),(127,)],{}),
    "gelu":("gelu_tanh","fp16",[(95,129)],{}),
}


def square128_inputs():
    from .fixtures import square128
    a,w,c=square128()
    a,w,c=(torch.tensor(v,dtype=torch.float16) for v in (a,w,c))
    return (a,w.T),c


def crosscheck(folder,programs,dtype,image,expected,mesh,rtl=True):
    folder.mkdir(parents=True)
    emit_programs(programs,folder/"program")
    (folder/"input.bin").write_bytes(image)
    subprocess.run([BUILD/"npu-sim",dtype,folder/"program",folder/"input.bin",folder/"cmodel"],check=True)
    answer=folder/"cmodel/shared.bin"
    require(answer.read_bytes()==expected,"CLI and independent expectation or C ABI disagree")
    traces=[folder/"cmodel/trace.csv"]
    if rtl:
        subprocess.run([sys.executable,ROOT/"rtl/check.py",folder/"program",folder/"rtl",
                        "--shared-blocks",str(len(image)//512),"--seed","32771"],check=True,stdout=subprocess.PIPE)
        traces.append(folder/"rtl/trace.csv")
    info=replay(folder/"program",folder/"sim",mesh_binary=mesh,shared_blocks=len(image)//512,compare_trace=traces)
    return dict(**summarize(info),rounds=info["rounds"],trace_sha256=info["trace_sha256"],
                output_sha256=sha(answer),rtl_issue="MATCH" if rtl else "NOT_RUN")


def run_case(name,out,mesh,rtl=True):
    op,dtype,shapes,attrs=CASES[name]
    task=standalone(op,shapes,**attrs)
    device=Device()
    values,expected=square128_inputs() if name=="square128" else (random_inputs(task,dtype,2026),None)
    if expected is None:
        expected=reference(task,values)
    original=make_image(task,values,dtype)
    baseline=None
    def gate(programs):
        nonlocal baseline
        out=device.launch(programs,original.copy(),dtype)
        if baseline is None:
            baseline=out
        require(baseline==out,"schedule altered bits")
        require(out[:task.output.base*512]==original[:task.output.base*512],"input mutation")
        return judge(read_tensor(out,task.output,dtype),expected,exact=name=="square128")
    result=search(task,gate,dtype=dtype,rank_matrix=False)
    result.update(name=name,op=op,dtype=dtype,shapes=shapes,attrs=attrs,seed=2026,
                  source="synthetic",linked=[])
    out.mkdir(parents=True)
    write_json(out/"search.json",result)
    # Challenge the fast winner with full feedback, and include the best distinct dataflow.
    proxy=result["winner"]
    schedule=result["trials"]
    require(schedule[0]["phase"]==0,"serial control does not fit ROM")
    by_cost=sorted(schedule,key=lambda row:row["cycles"])
    ids=list(dict.fromkeys([0,proxy]+[r["id"] for r in by_cost[:2]]))
    for idx in ids:
        p=generate(task,Plan(**schedule[idx]["plan"]))
        metrics=crosscheck(out/f"trial-{idx:02}",p,dtype,original,baseline,mesh,rtl)
        result["linked"].append(dict(id=idx,**metrics))
    selected=min(result["linked"],key=lambda m:(m["cycles"],m["bytes"],m["byte_hops"],m["id"]))
    control=result["linked"][0]
    result["feedback"]=dict(winner=selected["id"],ratio=control["cycles"]/selected["cycles"],
                            proxy_reversed=selected["id"]!=proxy,scope="linked finalists only")
    # Differently distributed data, no fitting or re-ranking on this holdout.
    require(HOLDOUT_SEED not in ADMISSION_SEEDS and HOLDOUT_SEED!=result["seed"],
            "holdout overlaps admission or search")
    xs=random_inputs(task,dtype,HOLDOUT_SEED,0.75)
    image=make_image(task,xs,dtype)
    answers=[device.launch(generate(task,Plan(**schedule[j]["plan"])),image.copy(),dtype)
             for j in (0,selected["id"])]
    require(answers[0]==answers[1],"holdout regression")
    result["holdout"]=dict(seed=HOLDOUT_SEED,dtype=dtype,profile=device.exp_profile,
                            input_sha256=hashlib.sha256(image).hexdigest(),
                            **judge(read_tensor(answers[1],task.output,dtype),reference(task,xs)))
    write_json(out/"verdict.json",result)
    print(name,len(schedule),proxy,selected["id"],control["cycles"],selected["cycles"],flush=True)
    return dict(name=name,dtype=dtype,op=op,candidates=len(schedule),proxy=proxy,
                control=control,selected=selected,**result["feedback"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--mesh-binary",type=Path,default=DEFAULT_BINARY)
    ap.add_argument("--case",choices=CASES,action="append")
    ap.add_argument("--skip-rtl",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True)
    results=[run_case(name,args.out/name,args.mesh_binary,not args.skip_rtl) for name in (args.case or CASES)]
    write_json(args.out/"summary.json",dict(grade="HYBRID_ESTIMATE",measurement="UNMEASURED",cases=results))
