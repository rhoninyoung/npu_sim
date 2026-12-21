"""Reproduce token reuse, test the optional stamp adapter, compare two simulators."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
NPU=HERE.parents[1]
sys.path.insert(0,str(NPU.parent))
from npu.isa import assemble,emit_programs,expand,require,sha,write_json
from npu.machine import verify

SOURCES=sorted((NPU/"rtl").glob("m16_*.sv"))+[HERE/"m16_dma_guard.sv",HERE/"duel_tb.sv"]
ROM="""VFIL 0,0
LOOP 2,4
TDMA_LD {t},0,0
WAIT {t}
LDS 1,0
VST 0,0
EXIT
"""


def invoke(directory,log,args):
    with (directory/log).open("w") as fd:
        proc=subprocess.run(args,cwd=directory,stdout=fd,stderr=subprocess.STDOUT,timeout=150)
    text=(directory/log).read_text()
    require(proc.returncode==0,f"{args[0]} failed: {text[-1500:]}")
    return text


def simulate(directory,sim,blue):
    directory.mkdir()
    with tempfile.TemporaryDirectory() as build:
        if sim=="iverilog":
            binary=Path(build)/"duel.vvp"
            cmd=[sim,"-g2012","-s","duel_tb",f"-Pduel_tb.BLUE={int(blue)}","-o",binary]
            run=["vvp",binary]
        else:
            cmd=[sim,"--binary","--timing","--top-module","duel_tb",f"-GBLUE=1'b{int(blue)}",
                 "-j","3","--Mdir",build]
            run=[Path(build)/"Vduel_tb"]
        invoke(directory,"compile.log",cmd+SOURCES)
        output=invoke(directory,"simulation.log",run)
    require(f"DONE blue={int(blue)}" in output and "ALL_SLOTS_PASS simultaneous=64" in output
            and output.count("CASE round=")==15 and output.count("TRAP mode=")==3,"coverage")
    return directory/"events.csv"


def audit(path,programs,blue):
    windows=defaultdict(list)
    injected=[]
    clean=[]
    with path.open() as fd:
        for row in csv.DictReader(fd):
            kind=row["event"].strip()
            require(kind in ("D","R","I"),"bad trace")
            k=(int(row["round"]),int(row["scenario"]),int(row["core"]))
            event=dict(kind=kind,tick=int(row["tick"]),seq=int(row["seq"]),pc=int(row["pc"]),
                       word=int(row["word_or_done"],16),stamp=int(row["stamp"],16),
                       lane=int(row["lane"],16))
            windows[k].append(event)
            if kind!="I":
                injected.append((*k,kind,event["tick"],event["stamp"]))
            if k[1]==0:
                clean.append((k,event))
    require(len(windows)==5*3*16,"missing cases")
    findings=[]
    for (r,s,c),events in windows.items():
        issued=[e for e in events if e["kind"]=="I"]
        real=[e for e in events if e["kind"]=="D"]
        stale=[e for e in events if e["kind"]=="R"]
        require(len(real)==2 and len(stale)==int(s!=0),"unexpected completion stream")
        expected=[(seq,pc,programs[c][pc]) for seq,pc in enumerate(expand(programs[c]))]
        require([(e["seq"],e["pc"],e["word"]) for e in issued]==expected,"ISA divergence")
        require(all(a["tick"]<b["tick"] for a,b in zip(issued,issued[1:])),"non-monotonic issue")
        require(issued[2]["stamp"]!=issued[6]["stamp"],"repeated static PC has same stamp")
        for index,j in enumerate((2,6)):
            submit,wait,load=issued[j:j+3]
            genuine=real[index]
            require(genuine["stamp"]==submit["stamp"] and genuine["word"]==1<<(c%4),"true completion lost")
            require(submit["tick"]<genuine["tick"],"completion before launch")
            early=wait["tick"]<=genuine["tick"]
            wrong=load["lane"]!=0x3c00
            fail=(not blue and s!=0 and index==1)
            require(early==wrong==fail,"unexpected behavioral result")
            if s and index==1:
                old=issued[2] if s==1 else [e for e in windows[(r,1,c)] if e["kind"]=="I"][6]
                require(stale[0]["stamp"]==old["stamp"]!=submit["stamp"],"not a stale identity")
                require(submit["tick"]<stale[0]["tick"]<genuine["tick"],"injection time")
                require(stale[0]["word"]==(0 if blue else 1<<(c%4)),"wrong quarantine")
                findings.append((r,s,c,submit["tick"],stale[0]["tick"],wait["tick"],load["tick"],
                                 genuine["tick"],f'{load["lane"]:04x}',int(early),int(wrong)))
    require(len(findings)==160,"injection count")
    return findings,injected,clean


def run(out):
    out.mkdir(parents=True)
    programs=[assemble(ROM.format(t=c%4)) for c in range(16)]
    require(verify(programs,1)["dynamic"]==176,"invalid fixture")
    emit_programs(programs,out/"program")
    invoke(out,"lint.log",["verilator","--lint-only","-Wall","--top-module","m16_dma_guard",SOURCES[-2]])
    traces={}
    for sim in ("iverilog","verilator"):
        for blue in (False,True):
            name="blue" if blue else "red"
            trace=simulate(out/f"{sim}-{name}",sim,blue)
            result=audit(trace,programs,blue)
            if sim=="iverilog":
                traces[name]=(sha(trace),*result)
                with (out/f"{name}.csv").open("w",newline="") as fd:
                    writer=csv.writer(fd)
                    writer.writerow(["round","scenario","core","request","replay","wait","lds",
                                     "real_done","lane","early_wait","wrong_lane"])
                    writer.writerows(result[0])
            else:
                require(traces[name]==(sha(trace),*result),"simulator disagreement")
            print(sim,name,"audited",flush=True)
    require(traces["red"][2:]==traces["blue"][2:],"non-identical stimulation or clean behavior")
    stats={}
    for name,(digest,rows,_,_) in traces.items():
        stats[name]=dict(events_sha256=digest,injected=len(rows),early_wait=sum(r[-2] for r in rows),
                         wrong_lane=sum(r[-1] for r in rows))
    report=dict(status="PASS",abi="mesh16.v0.2",candidate="launch32 + dynamic_seq20",
                meaning="Fault injection reproduced, clean traces equal, guarded reconfirmation passed",
                scope="Control RTL plus behavioral observation of one local lane. No NI payload or Mesh timing.",
                assumption="Exactly-once delivery deliberately violated only by the two replay scenarios.",
                simulators=["Icarus","Verilator"],identical_traces=True,
                healthy_core_jobs=80,negative_cases=3,simultaneous_completions=64,
                sources={str(f.relative_to(NPU)):sha(f) for f in SOURCES+[Path(__file__).resolve(),NPU/"spec/isa.json"]},
                **stats)
    write_json(out/"summary.json",report)
    print(report["status"],stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory",type=Path)
    run(parser.parse_args().new_directory.resolve())
