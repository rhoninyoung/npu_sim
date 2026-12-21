"""Exercise actual payloads on an independent 6x6 RTL Mesh without importing timing."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from npu.isa import require,sha,write_json


def check(trial,out):
    src=[HERE/"npu_xy.sv",HERE/"npu_df.sv"]
    out.mkdir(parents=True)
    with (trial/"sim/adapter.csv").open() as f:
        transfers=list(csv.DictReader(f))
    initial=(trial/"input.bin").read_bytes()
    final=(trial/"cmodel/shared.bin").read_bytes()
    require(len(initial)==len(final) and 0<len(transfers)<=16384,"image or traffic size")
    ordered=[[] for _ in range(36)]
    seen=set()
    for row in transfers:
        c=int(row["core"])
        home=7+c%4+6*(c//4)
        shared=int(row["mesh_address"],0)>>30
        b=int(row["shared_block"])
        require(0<=c<16 and 0<=b<len(initial)//512 and row["id"] not in seen,"invalid transaction")
        seen.add(row["id"])
        require(shared==(6,12,18,24,11,17,23,29)[(b^(b>>3))&7],"not an XOR8 trace")
        if row["op"]=="R":
            origin,dest,data=shared,home,initial
        else:
            require(row["op"]=="W","traffic type")
            origin,dest,data=home,shared,final
        ordered[origin].append((int(row["offer"]),dest,data[512*b:512*b+512]))
    words=[]
    ranges=[]
    hops=0
    for src_id,entries in enumerate(ordered):
        begin=len(words)
        for _,dst,payload in sorted(entries,key=lambda x:x[0]):
            hops+=4*(abs(src_id%6-dst%6)+abs(src_id//6-dst//6))
            for k in range(0,512,128):
                bits=int.from_bytes(payload[k:k+128],"little")
                word=(bits<<28)|(len(words)<<12)|(src_id<<6)|dst
                words.append(f"{word:0263x}\n")
        ranges.append(f"{begin} {len(words)}\n")
    (out/"words.hex").write_text("".join(words))
    (out/"ranges.txt").write_text("".join(ranges))
    subprocess.run(["verilator","--lint-only","-Wall","--top-module","npu_df",*src],cwd=out,check=True)
    subprocess.run(["iverilog","-g2012","-s","mesh_tb","-P",f"mesh_tb.N={len(words)}","-o","dut.vvp",
                    *src,HERE/"mesh_tb.sv"],cwd=out,check=True)
    runs=[]
    for seed in (0,72391):
        run=subprocess.run(["vvp","dut.vvp",f"+SEED={seed}"],cwd=out,capture_output=True,text=True,timeout=120)
        (out/f"sim-{seed}.log").write_text(run.stdout+run.stderr)
        m=re.search("MESH_PASS flits=(\\d+) cycles=(\\d+) stalls=(\\d+)",run.stdout)
        require(run.returncode==0 and m and int(m[1])==len(words),run.stdout+run.stderr)
        runs.append(dict(seed=seed,cycles=int(m[2]),eject_stalls=int(m[3])))
    result=dict(status="PASS",routers=36,flits=len(words),bytes=128*len(words),expected_xy_flit_hops=hops,
                payload_bits=1024,metadata_bits=28,transactions=len(transfers),runs=runs,
                scope="DF payload, saturated source queues, testbench cycles only",
                sha256={p.name:sha(p) for p in (*src,HERE/"mesh_tb.sv",trial/"sim/adapter.csv",out/"words.hex")})
    write_json(out/"summary.json",result)
    print(result["flits"],runs)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trial",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    check(args.trial,args.out)
