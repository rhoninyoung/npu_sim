"""Check one isolated WAIT.M instruction proposal on existing admitted ROMs."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
NPU=HERE.parents[1]
ROOT=NPU.parent
sys.path.insert(0,str(ROOT))
from npu import isa
from npu.experiments.waitmask import prototype as candidate
from npu.runtime import Device

require=isa.require


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(programs):
    return digest(b"".join(len(p).to_bytes(4,"little")+isa.pack(p) for p in programs))


def invoke(directory,name,cmd):
    with (directory/name).open("w") as log:
        proc=subprocess.run(cmd,cwd=directory,stdout=log,stderr=subprocess.STDOUT,timeout=90)
    text=(directory/name).read_text()
    require(proc.returncode==0,text[-1200:])
    return text


def oracle(word,b,c,d,v,cancel,ready):
    # Set semantics independent of the DUT bitwise equations.
    def slots(bits):
        return {i for i in range(4) if bits&(1<<i)}
    def bits(items):
        return sum(1<<i for i in items)
    allocated,finished,arriving=map(slots,(b,c,d))
    chosen=slots(word>>48)
    legal=(word>>56==4 and (word>>48)&255 in range(1,16) and word%(1<<48)==0)
    valid=legal and chosen<=allocated
    trap=(v and not valid) or not finished<=allocated or not arriving<=allocated-finished
    offer=v and not cancel and not trap and chosen<=finished
    accept=offer and ready
    published=chosen if accept else set()
    after=finished if cancel or trap else (finished|arriving)-published
    return ((trap<<14)|(offer<<13)|(accept<<12)|(bits(published)<<8)|
            (bits(allocated-published)<<4)|bits(after))


def rtl(dest,temp):
    cases=0
    with (temp/"vectors.txt").open("w") as f:
        def submit(*args):
            nonlocal cases
            cases+=1
            print(*(f"{value:x}" for value in args),f"{oracle(*args):04x}",file=f)
        for b in range(16):
            for c in range(16):
                if c&~b:
                    continue
                for m,d,v,cancel,ready in itertools.product(range(16),range(16),range(2),range(2),range(2)):
                    submit(4<<56|m<<48,b,c,d,v,cancel,ready)
        for bit in (*range(48),*range(52,64)):
            submit(candidate.encode(15)^(1<<bit),15,15,0,1,0,1)
        submit(candidate.encode(1),1,3,0,1,0,1)
    src=HERE/"m16_wait_mask.sv"
    invoke(dest,"verilator.log",["verilator","--lint-only","-Wall",src])
    invoke(dest,"iverilog.log",["iverilog","-g2012","-s","waitmask_tb","-o",temp/"tb",src,HERE/"waitmask_tb.sv"])
    log=invoke(temp,"test.log",["vvp","tb"])
    (dest/"test.log").write_text(log)
    require(f"WAITMASK_PASS rows={cases}" in log,"incomplete edge coverage")
    return dict(transitions=cases,vectors_sha256=isa.sha(temp/"vectors.txt"),
                completion_rule="registered",simulator="Icarus",lint="Verilator -Wall")


def negative():
    rejected=[]
    def fail(name,fn,*args):
        try:
            fn(*args)
        except ValueError:
            rejected.append(name)
            return
        raise ValueError(f"accepted {name}")
    for n in (0,16,255,-1):
        fail(f"mask-{n}",candidate.encode,n)
    fail("zero",candidate.decode,4<<56)
    for bit in (*range(48),*range(52,64)):
        fail(f"bit-{bit}",candidate.decode,candidate.encode(1)^(1<<bit))
    fail("legacy-decoder",isa.decode,candidate.encode(3))
    ex=isa.encode("EXIT")
    w0=isa.encode("WAIT",0)
    w1=isa.encode("WAIT",1)
    body=[w0,isa.encode("VFIL",0,0),w1]
    fail("nonadjacent",candidate.join,body,[0,2],3,set())
    fail("cross-op",candidate.join,body,[0,1,2],3,set())
    fail("duplicate",candidate.join,[w0,w0],[0,1],1,set())
    fail("idle",candidate.join,[w0,w1],[0,1],1,set())
    fail("loop-boundary",candidate.join,[w0,w1],[0,1],3,{1})
    fail("loop-body",candidate.lower,[isa.encode("LOOP",2,1),candidate.encode(1),ex])
    fail("macro-idle",candidate.expand_verified,[[candidate.encode(3),ex]]+[[ex]]*15,1)
    fail("macro-repeated",candidate.expand_verified,
         [[isa.encode("TDMA_LD",0,0,0),candidate.encode(1),candidate.encode(1),ex]]+[[ex]]*15,1)
    loop=isa.assemble("LOOP 2,4\nTDMA_LD 0,0,0\nTDMA_LD 1,1,1\nWAIT 0\nWAIT 1\nEXIT")
    require(candidate.fold(loop)==loop,"loop edited")
    return rejected


def order_equivalence():
    # Compare only the architectural state after the entire group has retired
    # and all genuine completions have arrived. Pending unselected slots survive.
    count=0
    for mask in range(1,16):
        tokens=[i for i in range(4) if mask&(1<<i)]
        for waits in itertools.permutations(tokens):
            for arrivals in itertools.permutations(range(4)):
                for phase in range(3):
                    busy=left=15
                    complete=right=retired=published=0
                    for cycle in range(14):
                        done=1<<arrivals[cycle] if cycle<4 else 0
                        ready=(cycle+phase)%3!=0
                        t=waits[retired] if retired<len(waits) else None
                        if t is not None and ready and complete&(1<<t):
                            complete^=1<<t
                            busy^=1<<t
                            retired+=1
                        complete|=done
                        value=oracle(candidate.encode(mask),left,right,done,int(not published),0,ready)
                        require(not value&(1<<14),"trap in valid permutation")
                        released=(value>>8)&15
                        require(released in (0,mask) and not (released&published),"partial publication")
                        published|=released
                        left,right=(value>>4)&15,value&15
                    require((busy,complete)==(left,right)==(15^mask,15^mask)
                            and retired==len(tokens) and published==mask,"terminal state drift")
                    count+=1
    return count


def order_check(device):
    # A non-contiguous subset releases tokens 3 and 1 while token 2 remains busy.
    p=isa.assemble("""TDMA_LD 3,0,0
TDMA_LD 1,1,1
TDMA_LD 2,2,2
WAIT 3
WAIT 1
LDS 0,0
TDMA_ST 3,0,3
TDMA_ST 1,1,4
WAIT 3
WAIT 2
WAIT 1
EXIT""")
    old=[p]+[[isa.encode("EXIT")]]*15
    packed,replayed,_=candidate.transform(old,5)
    require([candidate.decode(w) for w in packed[0] if w>>56==4]==[10,14] and replayed!=old,
            "expected canonical reordering")
    image=b"".join(bytes([i+1])*512 for i in range(5))
    for dtype in ("fp16","bf16"):
        raw=bytearray(image)
        try:
            device.launch(packed,raw,dtype)
        except ValueError:
            require(raw==image,"partial write from rejected production ROM")
        else:
            raise ValueError("production CModel unexpectedly accepted WAIT.M")
        for programs in (old,replayed):
            require(device.launch(programs,bytearray(image),dtype)==image[:1536]+image[:1024],
                    "independent loads and stores were not preserved")
    return dict(masks=[10,14],order_changed=True,dtypes=["fp16","bf16"],
                legacy_cmodel_raw_mask="REJECTED",order_schedules=order_equivalence())


def prepare(source,blocks,dest):
    programs=isa.load_programs(source)
    compact,replay,counts=candidate.transform(programs,blocks)
    dest.mkdir(parents=True)
    for i,code in enumerate(compact):
        (dest/f"c{i:02}.bin").write_bytes(isa.pack(code))
    require(candidate.expand_verified(isa.load_programs(dest),blocks)==replay,"serialization drift")
    counts.update(original_sha256=identity(programs),candidate_sha256=identity(compact),
                  expanded_sha256=identity(replay),order_changed=programs!=replay)
    return programs,replay,counts


def square128_case(root,device,dest):
    trial=root/"kernels/square128/trial-10"
    image=(trial/"input.bin").read_bytes()
    golden=(root/"regression/overlap/expected.bin").read_bytes()
    record=json.loads((root/"regression/summary.json").read_bytes())
    require(record["output_sha256"]==digest(golden) and (trial/"cmodel/shared.bin").read_bytes()==golden,
            "invalid 128³ golden")
    original,replay,count=prepare(trial/"program",len(image)//512,dest/"square128")
    for rom in (original,replay):
        require(device.launch(rom,bytearray(image),"fp16")==golden,"128³ mismatch")
    return dict(name="128³",dtype="fp16",source=str(trial.relative_to(root)),
                launches=[count],samples=1,input_sha256=digest(image),golden_sha256=digest(golden))


def check_tensor(actual,expected,dtype,record):
    require(digest(actual)==record["result"] and digest(expected)==record["oracle"],"admitted output drift")
    require(len(actual)==len(expected),"tensor length")
    def unpack(x):
        if dtype=="fp16":
            return (v for v, in struct.iter_unpack("<e",x))
        return (struct.unpack("<f",b"\x00\x00"+x[i:i+2])[0] for i in range(0,len(x),2))
    for a,b in zip(unpack(actual),unpack(expected)):
        require(math.isfinite(a) and math.isfinite(b)
                and abs(a-b)<=record["atol"]+record["rtol"]*abs(b),"tensor outside admitted tolerance")


def graphs(root,device,dest):
    summary=json.loads((root/"summary.json").read_bytes())
    require(summary["status"]=="PASS","missing graph suite")
    for source in summary["cases"]:
        graph=root/source["path"]
        info=json.loads((graph/"summary.json").read_bytes())
        output=info["output"]
        span=slice(output["base"]*512,(output["base"]+output["blocks"])*512)
        for label,cost in info["costs"].items():
            folder=graph/label
            gate=json.loads((folder/"gate.json").read_bytes())
            require(isa.sha(folder/"gate.json")==cost["gate_sha256"]
                    and gate["status"]=="PASS" and gate["bitwise_equivalent"]
                    and gate["exp"]==device.exp_profile and gate["isa"]==isa.sha(isa.ISA_FILE),"invalid gate")
            programs=[]
            for i,identity_expected in enumerate(gate["roms"]):
                job=prepare(folder/f"k{i}",gate["blocks"],dest/graph.name/label/f"k{i}")
                require(job[2]["original_sha256"]==identity_expected,"wrong input ROM")
                programs.append(job)
            require([s["seed"] for s in gate["samples"]]==[2026,8913,3319],"fixture drift")
            for proof in gate["samples"]:
                seed=proof["seed"]
                base=(graph/f"{seed}.in").read_bytes()
                require(digest(base)==proof["initial"],"wrong seed")
                ref=bytearray(base)
                compact=bytearray(base)
                for i,(original,replay,_) in enumerate(programs):
                    device.launch(original,ref,gate["dtype"])
                    device.launch(replay,compact,gate["dtype"])
                    require(ref==compact,"expanded program changed intermediate Shared bytes")
                    if seed==2026:
                        require(compact==(folder/f"k{i}.out").read_bytes(),"unmatched admitted image")
                check_tensor(compact[span],(graph/f"{seed}.golden").read_bytes(),gate["dtype"],proof)
            yield dict(name=graph.name,variant=label,selected=(label==info["winner"]),
                       launches=[r[2] for r in programs],samples=len(gate["samples"]),
                       dtype=gate["dtype"],gate_sha256=isa.sha(folder/"gate.json"))


def total(rows):
    launches=[item for row in rows for item in row["launches"]]
    data={k:sum(item[k] for item in launches) for k in ("static","dynamic","masks","saved","compact_dynamic")}
    return dict(program_sets=len(rows),launches=len(launches),samples=sum(r["samples"] for r in rows),
                no_savings=sum(not any(t["saved"] for t in r["launches"]) for r in rows),
                reordered_launches=sum(k["order_changed"] for k in launches),
                percentage=round(100*data["saved"]/data["dynamic"],4),**data)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory",type=Path)
    parser.add_argument("--baseline",type=Path,default=ROOT/"runs/qualification")
    parser.add_argument("--graphs",type=Path,default=ROOT/"runs/operators/ops")
    args=parser.parse_args()
    out=args.new_directory.resolve()
    out.mkdir(parents=True)
    rejected=negative()
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        lib=temp/"libwait_ref.dylib"
        invoke(out,"build.log",["c++","-std=c++17","-O2","-fno-fast-math","-ffp-contract=off",
                                "-shared","-fPIC",NPU/"cmodel/model.cpp","-o",lib])
        device=Device(lib)
        ordering=order_check(device)
        square128=square128_case(args.baseline,device,out)
        rows=list(graphs(args.graphs,device,out))
        require(rows,"empty suite")
        isa.write_json(out/"cases.json",[square128,*rows])
        print("numerical gate passed",len(rows),flush=True)
        edges=rtl(out,temp)
    report=dict(status="PASS",candidate="WAIT.M 0x04",baseline=isa.ABI,rtl=edges,
                scope="CModel macro expansion plus standalone WAIT.M transition; no integrated RTL timing",
                exp_profile=device.exp_profile,square128=total([square128]),graphs=total(rows),
                selected_graphs=total([r for r in rows if r["selected"]]),
                rejected=rejected,permutation=ordering,measurement="UNMEASURED",
                source_sha256={str(s.relative_to(NPU)):isa.sha(s) for s in
                               [*sorted(HERE.glob("*.py")),*sorted(HERE.glob("*.sv")),
                                NPU/"cmodel/model.cpp",NPU/"cmodel/numeric.hpp",isa.ISA_FILE]})
    isa.write_json(out/"summary.json",report)
    print(report["status"],report["square128"],report["graphs"],report["selected_graphs"],edges)


if __name__=="__main__":
    main()
