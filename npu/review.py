"""Cross-artifact acceptance. Rebuild hashes and ROMs, never promote an absent stage."""
import argparse
import csv
import json
from pathlib import Path
import re
from .execute import load_package
from .tile.correlate import check_identity,account
from .isa import ROOT,ABI,ISA_FILE,load_programs,sha,require,write_json,pack
from .qualify import STAGES
from .oplab.samples import HOLDOUT_SEED
from .runtime import DEFAULT_LIB
import hashlib


def read(p):
    return json.loads(p.read_bytes())


def passed(path, status="PASS"):
    obj=read(path)
    require(obj.get("status")==status,f"invalid status for {path}")
    return obj


def trace_ok(program, sim):
    info=passed(sim/"summary.json","HYBRID_ESTIMATE")
    require(info["measurement"]=="UNMEASURED" and info["isa_sha256"]==sha(ISA_FILE),"ISA drift")
    for name,digest in info["program_sha256"].items():
        require(sha(program/name)==digest,"sim ROM drift")
    require(sha(sim/"trace.csv")==info["trace_sha256"],"timing identity")
    with (sim/"iterations.csv").open() as handle:
        last=list(csv.reader(handle))[-1]
    require(int(last[1])==0 and int(last[2])==info["cycles"],"unsettled Mesh")
    for name,digest in info["source_sha256"].items():
        require(sha(ROOT.parent/name)==digest,"sim source drift: "+name)
    return info


def check_kernel(root,r):
    name=r["name"]
    folder=root/"kernels"/name
    evidence=read(folder/"verdict.json")
    rows=evidence["trials"]
    holdout=evidence["holdout"]
    used={s["seed"] for row in rows for s in row["admission"]["samples"]}
    require(len(rows)==r["candidates"] and all(t["proof"] for t in rows) and
            holdout["seed"]==HOLDOUT_SEED and HOLDOUT_SEED not in used|{evidence["seed"]} and
            holdout["dtype"]==evidence["dtype"] and len(holdout["input_sha256"])==64 and
            all(holdout["profile"]==row["admission"]["profile"] for row in rows),
            "missing independent numeric gate")
    selected=min(evidence["linked"],key=lambda q:(q["cycles"],q["bytes"],q["byte_hops"],q["id"]))
    require(selected==r["selected"] and selected["id"]==r["winner"] and r["control"]==evidence["linked"][0],
            "winner mismatch")
    for q in evidence["linked"]:
        trial=folder/f'trial-{q["id"]:02}'
        info=trace_ok(trial/"program",trial/"sim")
        compiled=load_programs(trial/"program")
        require(hashlib.sha256(b"".join(pack(c) for c in compiled)).hexdigest()==rows[q["id"]]["program_sha256"],
                "search-to-launch drift")
        trace=sha(trial/"cmodel/trace.csv")
        require(trace==sha(trial/"rtl/trace.csv")==info["trace_sha256"]==q["trace_sha256"],"trace disagreement")
        require(sha(trial/"cmodel/shared.bin")==selected["output_sha256"]==q["output_sha256"],"different stores")
        require(all(info[k]==q[k] for k in ("dynamic","cycles","bytes","transactions","rounds")),"timing disagreement")
    trial=folder/f'trial-{selected["id"]:02}'
    hw=root/("system-"+name)
    actual=passed(hw/"summary.json")
    require(actual["input_sha256"]==sha(trial/"input.bin") and
            sha(hw/"trace.csv")==sha(trial/"cmodel/trace.csv") and
            sha(hw/"effects.csv")==sha(trial/"cmodel/effects.csv") and
            sha(hw/"shared.bin")==selected["output_sha256"],"datapath disagreement")
    if name in ("swiglu","gelu","softmax"):
        fixed=root/("fixed-"+name)
        reference=passed(fixed/"summary.json")
        require(sha(fixed/"shared.bin")==selected["output_sha256"] and
                reference["exp_profile"]=="exp.q56.v1" and not reference["exp_diagnostics"]["different_fp32"],
                "hardware exponential profile")
    for f,h in actual["source_sha256"].items():
        require(sha(ROOT/f)==h,f"RTL source drift {f}")
    return dict(name=name,op=r["op"],dtype=r["dtype"],shapes=evidence["shapes"],candidates=len(rows),
                finalists=len(evidence["linked"]),baseline=r["control"]["cycles"],best=selected["cycles"],
                speedup=r["ratio"],before_bytes=r["control"]["bytes"],after_bytes=selected["bytes"],
                proxy=r["proxy"],winner=r["winner"],schedule=rows[r["winner"]]["plan"],
                issue=actual["issued"],fma=actual["matrix"]*4096,vector=actual["vector"],
                numeric=rows[r["winner"]]["proof"],holdout=evidence["holdout"])


def check_graph(root,case):
    folder=root/"graphs"/case
    x=read(folder/"summary.json")
    require(sha(folder/"synthetic.pt2")==x["pt2_sha256"],"export drift")
    best=min(x["variants"],key=lambda k:(x["variants"][k]["linked_cycles"],x["variants"][k]["dma_bytes"]))
    require(x["winner"]==best and x["criterion"]=="linked_cycles","graph decision")
    for tag,r in x["variants"].items():
        bundle=folder/tag
        g,m,programs=load_package(bundle/"aot")
        result=passed(bundle/"result/result.json")
        require(result["manifest_sha256"]==sha(bundle/"aot/manifest.json"),"run from different package")
        require(len(programs)==len(r["per_launch"])==r["launches"] and bool(r["numeric"]),"incomplete graph")
        require(result["exp_profile"]=="exp.host_float","profile")
        traffic=cycles=0
        for i,entry in enumerate(m["launches"]):
            sim=trace_ok(bundle/"aot"/f"k{i:03}/program",bundle/"sim"/f"k{i:03}")
            require(sim["bytes"]==entry["bytes"] and sim["cycles"]==r["per_launch"][i],"graph sim mismatch")
            cycles+=sim["cycles"]
            traffic+=sim["bytes"]
        require(traffic==r["dma_bytes"] and cycles==r["linked_cycles"],"whole graph cost mismatch")
        require([sha(bundle/"result"/y["file"]) for y in result["outputs"]]==
                r["output_sha256"]==x["variants"]["serial"]["output_sha256"],"graph correctness drift")
    rtl=root/("rtl-"+case)
    a=passed(rtl/"summary.json")
    variant=folder/best
    require(len(a["launches"])==x["variants"][best]["launches"],"graph RTL count")
    for i,entry in enumerate(a["launches"]):
        trace=rtl/f"k{i:03}"
        require(sha(trace/"shared.bin")==entry["sha256"]==sha(variant/"result"/f"k{i:03}.out"),"RTL propagation")
        require(sha(trace/"trace.csv")==sha(variant/"sim"/f"k{i:03}/trace.csv"),"RTL graph issue mismatch")
    require([sha(rtl/f"output{i:03}.bin") for i in range(len(a["outputs"]))]==x["variants"][best]["output_sha256"],
            "graph RTL output")
    return dict(case=case,winner=best,variants=x["variants"])


def check_array(root):
    local=passed(root/"local/summary.json")
    evidence=[]
    for cores in (1,16):
        base=root/f"array{cores}"
        data=passed(base/"summary.json")
        require(data["cores"]==cores and len(data["cases"])==(3 if cores==16 else 2),"physical cores")
        for file,h in data["rtl_sha256"].items():
            src=[p for p in ROOT.rglob(file) if p.is_file()]
            require(len(src)==1 and sha(src[0])==h,"array RTL drift: "+file)
        for case,r in zip(["fp16","bf16","square128"],data["cases"]):
            run=base/case
            require(passed(run/"summary.json")==r and r["peak_issue"]==cores,"parallel ROM issue")
            require(r["shared_sha256"]==sha(run/"expected.bin")==sha(run/"shared.bin"),"array data mismatch")
            require(r["input_sha256"]==sha(run/"input.bin"),"array input drift")
            require(r["program_sha256"]==[sha(run/"program"/f"c{i:02}.bin") for i in range(16)],"ROM drift")
            evidence.append({k:r[k] for k in ("cores","dtype","issued","fma","lsu","scatter","gather","conflicts",
                                               "overlap","cycles","peak_issue","data")})
    aot=passed(root/"array-aot/summary.json")
    require([x["dtype"] for x in aot["cases"]]==["fp16","bf16"],"physical graph dtype")
    for case in aot["cases"]:
        loc=root/"array-aot"/case["dtype"]
        g,m,p=load_package(loc/"aot")
        require(g["dtype"]==case["dtype"] and case["active"]==16 and len(p)==1,"compiled GEMM")
        require(case["rtl"]["program_sha256"]==m["launches"][0]["sha256"],"AOT ROM mismatch")
        require(case["rtl"]["shared_sha256"]==sha(loc/"reference/k000.out")==sha(loc/"rtl/shared.bin"),
                "AOT RTL comparison")
    return dict(local=local,simulations=evidence,
                exported=[dict(dtype=c["dtype"],oracle=c["oracle"],edges=c["rtl"]["cycles"]) for c in aot["cases"]])


def replay_search(root):
    """Rebuild every distinct final-round ROM. Inputs are local, no PyTorch dependency."""
    from .runtime import Device
    from .kernels import Plan,generate
    from .ir import tasks
    from .tile.stream import generate_stream
    from .tile.cycles import simulate
    counts={}
    dev=Device()
    for tag in ("square128","tail"):
        d=root/"early-store"/tag
        graph,manifest,programs=load_package(d/"aot")
        t,=tasks(graph,manifest["placement"])
        data=(d/"picked/input.bin").read_bytes()
        expected=(d/"picked/shared.bin").read_bytes()
        trial=read(d/"aot/k000/blocking.json")
        checked=set()
        for i,r in enumerate(trial["trials"]):
            plan=Plan(**r["plan"])
            p=generate_stream(t,plan,r["rotation"]) if "rotation" in r else generate(t,plan)
            digest=hashlib.sha256(b"".join(map(pack,p))).hexdigest()
            require(i==r["id"] and digest not in checked and digest==r["program_sha256"],"candidate drift")
            if i==trial["winner"]:
                require(p==programs[0],"different winning ROM")
            checked.add(digest)
            t.check(p)
            require(dev.launch(p,bytearray(data),graph["dtype"])==expected,"candidate image mismatch")
            _,info=simulate(p,16,len(data)//512)
            require(all(v==r[k] for k,v in info.items()),"candidate prediction drift")
        counts[tag]=len(checked)
    return counts


def verify(root):
    for stage in STAGES:
        require(passed(root/f"{stage}.pass.json")["stage"]==stage,"stage label")
    array=check_array(root)
    array["timing"]=passed(root/"array-compare/summary.json")
    require(array["timing"]["issue_pairs"]==array["simulations"][-1]["issued"],"paired trace")
    correlation=passed(root/"correlation/summary.json")
    require(correlation["model_sha256"]==sha(ROOT/"tile/cycles.py") and not correlation["cycle_mismatches"],
            "clock model drift")
    require(len({r["case"] for r in correlation["rows"]})==len(correlation["rows"])==14
            and correlation["compared_issues"]==sum(r["issued"] for r in correlation["rows"]),
            "clock model coverage")
    for row in correlation["rows"]:
        f=root/row["case"]
        hw=passed(f/"summary.json")
        check_identity(f,hw)
        require(row["critical"]==account(f,hw["cycles"]),"edge accounting drift")
        require(sha(f/"issue.csv")==row["trace_sha256"] and hw["cycles"]==row["cycles"],
                "physical trace drift")
    require(sorted(row["prediction_sha256"] for row in correlation["rows"])==
            sorted(sha(q) for q in (root/"correlation").glob("*/predicted.csv")),"predictions drift")
    array["correlation"]=correlation
    array["rerank"]=passed(root/"array-rerank/summary.json")
    require(sha(root/"array16/array.vvp")==array["rerank"]["binary_sha256"],"build identity")
    require(len(array["rerank"]["runs"])==4 and all(r["output_sha256"]==sha(root/"array16/square128/shared.bin")
            for r in array["rerank"]["runs"]),"incompatible schedule executions")
    array["search"]=passed(root/"array-search/summary.json")
    array["compiler"]=passed(root/"blocking-aot/summary.json")
    target=load_package(root/"blocking-aot/aot")[1]
    winner=passed(root/"array-search/winner/summary.json")
    linked=trace_ok(root/"array-search/winner/program",root/"array-search/sim")
    require(target["launches"][0]["sha256"]==winner["program_sha256"] and
            target["predicted_rtl_edges"]==array["search"]["rtl"]==winner["cycles"] and
            linked["cycles"]==array["search"]["booksim"] and
            array["compiler"]["output_sha256"]==winner["shared_sha256"]==sha(root/"array16/square128/shared.bin"),
            "hardware-target promotion")
    early=passed(root/"early-store/summary.json")
    require(early["rtl_sha256"]==array["rerank"]["binary_sha256"],"stream build identity")
    for tag in ("square128","tail"):
        trial=early["cases"][tag]
        d=root/"early-store"/tag
        m=load_package(d/"aot")[1]
        log=read(d/"aot/k000/blocking.json")
        rows=log["trials"]
        best=min(rows,key=lambda r:(r["cycles"],r["data"],r["conflicts"],r["id"]))
        require(len(rows)==trial["candidates"] and log["winner"]==best["id"] and trial["selected"]==best,
                "stream search drift")
        require(m["schedule_target"]=="streaming-gemm" and m["predicted_rtl_edges"]==best["cycles"]
                and m["launches"][0]["sha256"]==passed(d/"picked/summary.json")["program_sha256"]
                and sha(d/"result/k000.out")==sha(d/"picked/shared.bin"),"stream compilation drift")
        baseline=root/"array-search/winner" if tag=="square128" else d/"previous"
        require(sha(baseline/"input.bin")==sha(d/"picked/input.bin") and
                sha(baseline/"shared.bin")==sha(d/"picked/shared.bin") and
                passed(baseline/"summary.json")["cycles"]==trial["before"]["cycles"],"paired images")
        for kind in (("picked",) if tag=="square128" else ("picked","previous")):
            path=d/kind
            sim=trace_ok(path/"program",d/(kind+"-sim"))
            hw=passed(path/"summary.json")
            require(sim["cycles"]==trial[kind]["booksim"] and sim["df_beats"]==hw["data"] and
                    trial[kind]["rtl"]==hw["cycles"]==trial["selected" if kind=="picked" else "before"]["cycles"],
                    "stream schedule mismatch")
    array["early"]=early
    kit=passed(root/"kit.json","PREPARED")
    require(len(set(kit["cases"]))==12 and kit["simulator"]=="VCS_NOT_RUN" and sha(root/kit["file"])==kit["sha256"] and
            passed(root/"kit-log-check/summary.json")["simulator"]=="ICARUS_LOG_CHECK_ONLY","VCS kit status")
    for file,digest in read(root/"vcs-kit/cases.json")["files"].items():
        require(sha(root/"vcs-kit"/file)==digest,"kit drift")
    array["vcs_kit"]=kit
    source=read(root/"source.json")
    from .fixtures import manifest
    require(source == manifest(), "synthetic input, reference or ISA drift")
    challenge=passed(root/"challenge.json")
    require(challenge["kernel_sha256"]==sha(ROOT/"kernels.py") and
            challenge["cmodel_sha256"]==sha(DEFAULT_LIB),"challenge inputs changed")
    units={}
    for key in ("unit","fixed-ctest","timing"):
        s=(root/f"logs/{key}.log").read_text()
        units[key]=int(re.search(r"Ran (\d+) tests",s)[1])
        require("OK" in s,"tests failed")
    for name in ["control","integration","float","float_square128","vector","exp","fixed-scalar","fixed-cancel",
                 "fixed-profile","cluster","fabric-square128","fabric-prefill","sfu-tests"]:
        passed(root/name/"summary.json")
    passed(root/"exp-challenge/summary.json","REPRODUCED")
    cluster=read(root/"cluster/summary.json")
    require(cluster["malformed_cases"]==5 and cluster["cycles_all_64_tokens_live"]>0,"NI coverage")
    require(len(passed(root/"capacity/summary.json","CHECKED_ADDRESS_RANGES")["cases"])==15,"capacity cases")
    kernels=[check_kernel(root,r) for r in read(root/"kernels/summary.json")["cases"]]
    require(len(kernels)==10,"kernel coverage")
    regression=passed(root/"regression/summary.json")
    require(regression["sanitized_finalists"]==sum(k["finalists"] for k in kernels),"sanitizer coverage")
    overlap=root/"regression/overlap"
    prev=trace_ok(overlap/"program",overlap/"sim")
    require(prev["cycles"]==regression["grid_cycles"] and
            sha(overlap/"expected.bin")==regression["output_sha256"]==sha(root/"system-square128/shared.bin"),
            "grid overlap crosscheck")
    graphs=[check_graph(root,f"{k}-{d}") for k in ("block","decode","residual") for d in ("fp16","bf16")]
    decimal=read(root/"decimal.json")
    require(not decimal["rtl_vs_decimal"] and decimal["lanes"]==sum(
        read(root/("fixed-"+k)/"summary.json")["exp_diagnostics"]["lanes"] for k in ("softmax","swiglu","gelu")),
        "Decimal crosscheck")
    design=read(root/"reprice/summary.json")
    for row in design["rows"]:
        q=next(v for v in kernels if v["name"]==row["case"])
        if row["variant"]!="reference":
            info=trace_ok(root/"kernels"/q["name"]/f'trial-{q["winner"]:02}'/"program",
                          root/"reprice"/q["name"]/row["variant"])
            require(info["cycles"]==row["cycles"] and info["bytes"]==q["after_bytes"],"changed schedule")
    return dict(status="PASS",abi=ABI,measurement="UNMEASURED",scope="presilicon functional and hybrid models",
                source=source,array=array,regression=regression,units=units,stages=list(STAGES),cluster=cluster,graphs=graphs,kernels=kernels,
                decimal=decimal,admission=challenge["admission"],design_rows=len(design["rows"]),
                candidates=sum(k["candidates"] for k in kernels),finalists=sum(k["finalists"] for k in kernels),
                graph_launches=sum(g["variants"][g["winner"]]["launches"] for g in graphs),
                source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sorted(ROOT.rglob("*"))
                               if f.is_file() and f.suffix in (".py",".cpp",".h",".hpp",".sv",".svh",".s",".sh",".json",".txt")})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--save",type=Path)
    ap.add_argument("--deep",action="store_true",help="rebuild and evaluate every final-round candidate")
    args=ap.parse_args()
    result=verify(args.root)
    if args.deep:
        result["rechecked_candidates"]=replay_search(args.root)
        print(result["rechecked_candidates"])
    if args.save:
        require(not args.save.exists(),"use a fresh summary path")
        write_json(args.save,result)
    print(dict(stages=len(result["stages"]),edge_checks=result["array"]["correlation"]["compared_issues"],
               **{k:result[k] for k in ("status","abi","candidates","finalists","graph_launches","units","measurement")}))
