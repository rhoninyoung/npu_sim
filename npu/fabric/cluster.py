"""Sixteen active controllers and three XY planes. Exact transport data/issue check."""
from pathlib import Path
import random
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from npu.isa import encode,emit_programs,require,write_json,sha
from npu.machine import verify
from npu.runtime import Device


def physical(i):
    return ((i^(i>>3))&7)*64+(i>>3)


def parse_hex(path):
    return b"".join(int(line,16).to_bytes(128,"little") for line in path.read_text().splitlines()
                     if line and not line.startswith("//"))


def router_checks(out):
    # Test both physical widths. Requests and acknowledgments share the 30-bit design.
    cases={}
    for width in (30,1057):
        name=f"router{width}"
        subprocess.run(["iverilog","-g2012","-s","router_tb","-P",f"router_tb.W={width}",
                        "-o",name+".vvp",HERE/"npu_xy.sv",HERE/"router_tb.sv"],cwd=out,check=True)
        run=subprocess.run(["vvp",name+".vvp"],cwd=out,text=True,capture_output=True,timeout=30)
        (out/(name+".log")).write_text(run.stdout+run.stderr)
        require(not run.returncode and run.stdout.strip()==f"PASS width={width} cases=800 drained=6000",
                run.stdout+run.stderr)
        cases[str(width)]=800
    subprocess.run(["iverilog","-g2012","-s","routes_tb","-o","routes.vvp",HERE/"npu_xy.sv",
                    HERE/"npu_df.sv",HERE/"routes_tb.sv"],cwd=out,check=True)
    routes=subprocess.run(["vvp","routes.vvp"],cwd=out,text=True,capture_output=True,timeout=60)
    (out/"routes.log").write_text(routes.stdout+routes.stderr)
    require(not routes.returncode and routes.stdout.strip()=="PASS routes=1296",
            routes.stdout+routes.stderr)
    return cases


def test(out):
    out.mkdir(parents=True)
    router_cases=router_checks(out)
    rng=random.Random(20261219)
    original=bytearray(rng.randbytes(512*512))
    expected=original.copy()
    private=bytearray(16*4*512)
    rom=[]
    # Permutations make all reads and writes unique and force cross-slice traffic.
    for c in range(16):
        p=[]
        for r in range(4):
            for store in (False,True):
                for token in range(4):
                    i=c+16*(token+4*r)
                    src=(37*i+19)%256
                    dst=256+(113*i+3)%256
                    p.append(encode("TDMA_ST" if store else "TDMA_LD",token,token,dst if store else src))
                    tile=original[src*512:src*512+512]
                    expected[dst*512:dst*512+512]=tile
                    index=(4*c+token)*512
                    private[index:index+512]=tile
                p.extend(encode("WAIT",token) for token in (3,0,2,1))
        rom.append(p+[encode("EXIT")])
    verify(rom,512,set(range(256)),set(range(256,512)),set(range(256,512)))
    emit_programs(rom,out/"program")
    result=Device().launch(rom,original.copy(),"bf16")
    require(result==expected,"C ABI disagrees with independent permutation")
    (out/"rom.hex").write_text("".join(f"{w:016x}\n" for p in rom for w in p+[0]*(128-len(p))))
    order=sorted(range(512),key=physical)
    (out/"shared.hex").write_text("".join(original[k:k+128][::-1].hex()+"\n"
            for i in order for k in range(i*512,i*512+512,128)))
    sources=sorted((HERE.parent/"rtl").glob("npu_*.sv"))+sorted(HERE.glob("npu_*.sv"))+[HERE/"cluster_tb.sv"]
    for name in ("ni","slice"):
        subprocess.run(["verilator","-Wall","--lint-only",HERE/f"npu_{name}.sv"],check=True,cwd=out)
    subprocess.run(["iverilog","-g2012","-s","cluster_tb","-o","system.vvp",*sources],cwd=out,check=True)
    proc=subprocess.run(["vvp","system.vvp"],text=True,capture_output=True,cwd=out,timeout=60)
    (out/"system.log").write_text(proc.stdout+proc.stderr)
    match=re.search(r"CLUSTER_PASS cycles=(\d+) waits=(\d+) all_tokens_busy=(\d+)",proc.stdout)
    require(not proc.returncode and match,proc.stdout+proc.stderr)
    lines=[[] for _ in range(16)]
    for line in (out/"issue.csv").read_text().splitlines():
        c,pc,word=line.split(",")
        require(len(lines[int(c)])==int(pc),"nonlinear PC")
        lines[int(c)].append(int(word,16))
    require(lines==rom,"issue mismatch")
    actual=parse_hex(out/"out.hex")
    require(actual==b"".join(expected[i*512:i*512+512] for i in order),"Shared mismatch")
    require(parse_hex(out/"private.hex")==private,"Core SPM mismatch")
    negative=HERE/"fault_tb.sv"
    subprocess.run(["iverilog","-g2012","-s","fault_tb","-o","fault.vvp",
                    HERE/"npu_ni.sv",HERE/"npu_slice.sv",negative],cwd=out,check=True)
    faults=subprocess.run(["vvp","fault.vvp"],text=True,capture_output=True,cwd=out,timeout=30)
    (out/"fault.log").write_text(faults.stdout+faults.stderr)
    require(faults.returncode==0 and "FAULT_PASS cases=5" in faults.stdout,faults.stdout+faults.stderr)
    sources.extend((negative,HERE/"router_tb.sv",HERE/"routes_tb.sv"))
    report=dict(status="PASS",router_cases=router_cases,isolated_routes=1296,malformed_cases=5,
                drain="all routers and endpoints empty",cores=16,routers_per_plane=36,planes=3,requests=256,responses=256,
                data_beats=2048,bytes=2048*128,issues=sum(map(len,rom)),tb_cycles=int(match[1]),
                wait_core_cycles=int(match[2]),cycles_all_64_tokens_live=int(match[3]),
                checked_shared_bytes=len(expected),checked_private_bytes=len(private),
                scope="DMA only; real controllers and XY planes, behavioral RAMs; no compute or AXI",
                sources={p.name:sha(p) for p in sources})
    write_json(out/"summary.json",report)
    print(report["status"],report["tb_cycles"])


if __name__=="__main__":
    test(Path(sys.argv[1]))
