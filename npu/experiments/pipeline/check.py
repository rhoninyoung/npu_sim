"""One physical BASELINE tile and its three Mesh planes, sweeping read-group lengths."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(ROOT))
from npu import isa, machine, runtime
from npu.isa import require, sha, write_json
from npu.tile import check as tile

BASELINE = ROOT/"runs/qualification/array1"
PIPE = HERE.parent/"memory/npu_local_pipe.sv"
BRIDGE = HERE/"npu_read_bridge.sv"
TB = HERE/"pipeline_tb.sv"
OPTIONS = {"baseline":None, "bridge":(0,0), "lsu":(1,0), "dma":(0,1), "both":(1,1)}
DTYPES = ("fp16","bf16")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load(dtype):
    p=BASELINE/dtype
    prog=isa.load_programs(p/"program")
    image=(p/"input.bin").read_bytes()
    expected=(p/"expected.bin").read_bytes()
    prior=json.loads((p/"summary.json").read_bytes())
    machine.verify(prog,len(image)//512)
    require(prior["status"]=="PASS" and prior["cores"]==1 and prior["dtype"]==dtype, "BASELINE case")
    require(prior["input_sha256"]==sha(p/"input.bin") and
            prior["shared_sha256"]==sha(p/"expected.bin")==sha(p/"shared.bin") and
            prior["program_sha256"]==[sha(p/"program"/f"c{c:02}.bin") for c in range(16)],"drift")
    require((prog,image,expected)==tile.synthetic(dtype,1), "integer dot product or fixture mismatch")
    require(runtime.Device().launch(prog,bytearray(image),dtype)==expected,"C ABI preflight")
    return prog,image,expected,prior


def packets(prog, image, golden):
    """Decode every DMA address, token, flit and payload from the launch image."""
    expected=defaultdict(list)
    instructions=[isa.decode(prog[0][pc]) for pc in isa.expand(prog[0])]
    outputs={l:s for op,args in instructions if op=="TDMA_ST" for _,l,s in [args]}
    require(len(outputs)==sum(op=="TDMA_ST" for op,_ in instructions),"output map not unique")
    local={}
    def chunks(blob,b):
        return [int.from_bytes(blob[i:i+32],"little") for i in range(512*b,512*b+512,32)]
    for op,args in instructions:
        if op in ("TDMA_LD","TDMA_ST"):
            t,l,s=args
            write=op=="TDMA_ST"
            home=(s&7)^((s>>3)&7)
            node=(11 if home>=4 else 6)+6*(home%4)
            request=(s<<14)|(t<<12)|(7<<6)|node
            reply=(s<<14)|(t<<12)|(node<<6)|7
            expected["ACK" if write else "AR"].append((0,reply if write else request))
            data=chunks(golden if write else image,s)
            if not write:
                local[l]=data
            for j in range(4):
                payload=sum(data[4*j+k]<<(256*k) for k in range(4))
                word=(payload<<33)|(int(write)<<32)|(j<<30)|(request if write else reply)
                expected["TX" if write else "RX"].append((0,word))
            key="GATHER" if write else "SCATTER"
            expected[key].extend((l*16+i,x) for i,x in enumerate(data))
        if op in ("LDS","STS"):
            l=args[1]
            data=local[l] if op=="LDS" else chunks(golden,outputs[l])
            expected[op].extend((l*16+i,x) for i,x in enumerate(data))
    return expected


def compile_variant(work, dest, options):
    rtl=tile.RTL
    flags=[]
    if options is not None:
        lsu,dma=options
        original=tile.HERE/"npu_tile.sv"
        key="npu_local #(.BLOCKS(BLOCKS)) local_spm"
        source=original.read_text()
        require(source.count(key)==1,"BASELINE instantiation changed")
        instance=f"npu_read_bridge #(.BLOCKS(BLOCKS),.PIPE_LSU(1'b{lsu}),.PIPE_DMA(1'b{dma})) local_spm"
        copy=dest/original.name
        copy.write_text(source.replace(key,instance))
        rtl=[f for f in rtl if f.name not in ("npu_local.sv","npu_tile.sv")]+[copy,BRIDGE,PIPE]
        flags=["-DBRIDGE"]
    tile.invoke(["verilator","--lint-only","-Wall","--top-module","npu_array","-GCORES=1",*rtl],
                dest,"lint.log")
    binary=work/"run.vvp"
    tile.invoke(["iverilog","-g2012","-s","pipeline_tb",*flags,"-o",binary,*rtl,
                 tile.HERE/"array_tb.sv",TB],dest,"build.log")
    return binary


def inspect(path, result, expect, bridge):
    events=read_rows(path/"events.csv")
    actual=defaultdict(list)
    for event in events:
        actual[event["channel"]].append((int(event["addr"],16),int(event["word"],16)))
    require(set(actual)==set(expect)|({"REQUEST0","REQUEST2"} if bridge else set()), "unknown channel")
    for name, items in expect.items():
        # Tokens can interleave across flows. Identities include sequence numbers
        # and all 1024 payload bits. LSU commits must also preserve order.
        require(Counter(items)==Counter(actual[name]), f"{name} packet, address or data mismatch")
        if name in ("LDS","STS"):
            require(items==actual[name],"wrong LSU commit order")
    if bridge:
        for p,channel in [(0,"LDS"),(2,"GATHER")]:
            req=f"REQUEST{p}"
            require([x for x,_ in actual[req]]==[x for x,_ in actual[channel]], "reordered read")
            pending=0
            for event in events:
                pending+=int(event["channel"]==req)-int(event["channel"]==channel)
                require(0<=pending<=2, "bad credit balance")
            require(pending==0,"pending reads")
    cycles=read_rows(path/"states.csv")
    require(len(cycles)==result["cycles"],"cycle coverage")
    # Distinguish WAIT from RAW and pipeline drain while the LSU is idle.
    issue=read_rows(path/"issue.csv")
    category=Counter()
    seq=0
    tokens={}
    for i,row in enumerate(cycles):
        require(int(row["cycle"])==i, "cycle numbering")
        st=int(row["state"])
        if row["issue"]=="1":
            require(st==0 and int(issue[seq]["cycle"])==i, "issue boundary")
            op,args=isa.decode(int(issue[seq]["word"],16))
            if op in ("TDMA_LD","TDMA_ST"):
                tokens[args[0]]=op
            if op=="WAIT":
                del tokens[args[0]]
            category["issue"]+=1
            seq+=1
        elif st==0:
            op,args=isa.decode(int(issue[seq]["word"],16))
            if op in ("MMA","STS","EXIT"):
                category["matrix_wait"]+=1
            else:
                require(op=="WAIT" and args[0] in tokens,"unexplained idle cycle")
                category["wait_load" if tokens[args[0]]=="TDMA_LD" else "wait_store"]+=1
        else:
            category[{1:"lds",2:"sts"}[st]]+=1
    require(sum(category.values())==result["cycles"] and not tokens and seq==len(issue),"timeline")
    return dict(cycles_by_state=dict(category),verified_channels={k:len(v) for k,v in actual.items()},
                events_sha256=sha(path/"events.csv"),issue_sha256=sha(path/"issue.csv"))


def run(out):
    out=out.resolve()
    out.mkdir(parents=True)
    fixtures={dt:load(dt) for dt in DTYPES}
    gate={dt:dict(cmodel="PASS",integer_oracle="PASS",input_sha256=data[3]["input_sha256"],
                  program_sha256=data[3]["program_sha256"],golden_sha256=data[3]["shared_sha256"])
          for dt,data in fixtures.items()}
    write_json(out/"preflight.json",gate)
    results={}
    keys=("cycles","issued","req","data","ack","lsu","scatter","gather","conflicts","overlap",
          "checked_bytes","fma","shared_sha256","input_sha256","program_sha256","op_counts")
    for variant,options in OPTIONS.items():
        folder=out/variant
        folder.mkdir()
        results[variant]={}
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            work=Path(tmp)
            binary=compile_variant(work,folder,options)
            for dt,(prog,image,golden,prior) in fixtures.items():
                case=work/dt
                result=tile.run(case,binary,1,dt,prog,image,golden)
                for key in keys:
                    if variant not in ("baseline","bridge") and key in ("cycles","conflicts","overlap"):
                        continue
                    require(result[key]==prior[key],f"{variant} {dt} drift {key}")
                if variant in ("baseline","bridge"):
                    require((case/"issue.csv").read_bytes()==(BASELINE/dt/"issue.csv").read_bytes(),
                            "control does not reproduce BASELINE timing")
                more=inspect(case,result,packets(prog,image,golden),options is not None)
                dst=folder/dt
                dst.mkdir()
                for name in ("events.csv","states.csv","issue.csv","sim.log","shared.bin","summary.json"):
                    shutil.copy2(case/name,dst/name)
                results[variant][dt]={k:result[k] for k in keys if not k.endswith("sha256")}
                results[variant][dt].update(more)
    table=[]
    for dt in DTYPES:
        base=results["baseline"][dt]["cycles"]
        for name in OPTIONS:
            case=results[name][dt]
            case["saved"]=base-case["cycles"]
            case["ratio"]=round(base/case["cycles"],6)
            table.append([dt,name,case["cycles"],case["saved"],case["ratio"],case["conflicts"],
                          *[case["cycles_by_state"].get(key,0) for key in
                            ("issue","lds","sts","matrix_wait","wait_load","wait_store")]])
    with (out/"results.csv").open("w",newline="") as stream:
        w=csv.writer(stream)
        w.writerow("dtype,variant,cycles,saved,ratio,conflicts,issue,lds,sts,matrix_wait,wait_load,wait_store".split(","))
        w.writerows(table)
    sources=[*tile.RTL,tile.HERE/"array_tb.sv",Path(tile.__file__),PIPE,BRIDGE,TB,Path(__file__).resolve()]
    report=dict(status="PASS",measurement="UNMEASURED",hardware_correlation="NOT_RUN",
                scope="one BASELINE compute core + 3 Mesh planes + NI + 8 shared endpoints, no DDR",
                shape=[32,32,48],shape_order="MNK",simulation="Icarus RTL, Verilator lint",
                cmodel_sha256=sha(runtime.DEFAULT_LIB),inputs=gate,variants=results,
                source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sources})
    write_json(out/"summary.json",report)
    print((out/"results.csv").read_text(),end="")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--baseline",type=Path,default=BASELINE)
    args=cli.parse_args()
    BASELINE=args.baseline.resolve()
    run(args.out)
