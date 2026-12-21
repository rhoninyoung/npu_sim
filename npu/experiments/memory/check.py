"""Cycle-by-cycle RTL duel for the local SPM. Run after sourcing npu/env.sh."""
import argparse
from collections import Counter, deque
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASELINE = ROOT/"runs/qualification/array16/square128"
SOURCES = [ROOT/"npu/tile/m16_local.sv", HERE/"m16_local_pipe.sv", HERE/"memory_tb.sv"]
SEED = 210371
BEATS = 32*16
PORTS = range(3)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def pack(values, width):
    return sum(value << (width*p) for p,value in enumerate(values))


def square128_reads():
    """Extract BASELINE core 0's actual LDS sources and the four chunks per DMA store."""
    rom = (BASELINE/"program/c00.bin").read_bytes()
    src, dst = [(BASELINE/f).read_bytes() for f in ("input.bin","shared.bin")]
    check(dst == (BASELINE/"expected.bin").read_bytes(), "BASELINE snapshot is not golden")
    loads, stores, pending, local = [], [], {}, {}
    for word, in struct.iter_unpack("<Q",rom):
        op, token, block, shared = word>>56, word>>48 & 255, word>>16 & 65535, word & 65535
        if op == 1:
            pending[token] = (block,shared)
        elif op == 3 and token in pending:
            b,s = pending.pop(token)
            local[b] = s
        elif op in (16,2):
            start = (local[block] if op==16 else shared)*512
            blob = (src if op==16 else dst)[start:start+512]
            check(len(blob)==512 and block<32, "bad BASELINE transfer")
            setup = [(block*16+i, int.from_bytes(blob[i*32:i*32+32],"little")) for i in range(16)]
            if op==16:
                loads.append(setup)
            else:
                stores.extend(setup[i:i+4] for i in range(0,16,4))
        else:
            check(op in (3,17,32,33,255), "unexpected flow in 128³ ROM")
    check(len(loads)==32 and len(stores)==16 and not pending, "BASELINE traffic changed")
    return loads,stores


def read(addr):
    return (addr,None)


def streams(port, commands):
    return [commands if p==port else [] for p in PORTS]


class Model:
    """Independent abstract per-port FIFO and per-bank scheduling model."""
    def __init__(self, vectors, case_id, blue):
        self.file, self.case, self.blue = vectors, case_id, blue
        self.mem = {}
        self.stats = Counter()
        self.words = [hashlib.sha256() for _ in PORTS]
        self.banks, self.clients = Counter(), Counter()
        self.tick([None]*3, reset=True, measured=False)

    def tick(self, req, sink=7, reset=False, measured=True):
        if reset:
            self.q = [deque() for _ in PORTS]
            self.turn = [0]*16
            self.wait = [0]*3
        valid = [r is not None for r in req]
        addr = [r[0] if r else 0 for r in req]
        store = [bool(r and r[1] is not None) for r in req]
        payload = [r[1] if r and r[1] is not None else 0 for r in req]
        bad = [valid[p] and addr[p]>=BEATS and not reset for p in PORTS]
        resp = [bool(q) for q in self.q]
        eligible = [not reset and valid[p] and not bad[p] and
                    ((store[p] or len(self.q[p])<2) if self.blue else not resp[p]) for p in PORTS]
        winners = set()
        clash = False
        for b in {a%16 for a in addr}:
            contenders = [p for p in PORTS if eligible[p] and addr[p]%16 == b]
            if contenders:
                winner = min(contenders, key=lambda p:(p-self.turn[b])%3)
                self.turn[b] = (winner+1)%3
                winners.add(winner)
                clash |= len(contenders)>1
        if self.blue:
            ready = [p in winners for p in PORTS]
        else:
            check(sink==7, "BASELINE has no independent response backpressure")
            ready = [resp[p] or (store[p] and p in winners) for p in PORTS]
        ret = [q[0] if q else (0,0) for q in self.q]
        fields = [self.blue,measured,not reset,pack(valid,1),pack(store,1),pack(addr,18),
                  pack(payload,256),sink,pack(ready,1),pack(resp,1),
                  pack([a for a,d in ret],18),pack([d for a,d in ret],256),clash,any(bad)]
        self.file.write(str(self.case)+" "+" ".join(format(int(x),"x") for x in fields)+"\n")
        if measured:
            self.stats["cycles"] += 1
            self.stats["conflicts"] += int(clash)
            self.stats["faults"] += int(any(bad))
            self.stats["parallel3"] += len(winners)==3
        for p in PORTS:
            self.wait[p] = self.wait[p]+1 if eligible[p] and p not in winners else 0
            check(self.wait[p]<=2, "eligible request starved")
            if measured:
                self.stats["max_arbitration_losses"] = max(self.stats["max_arbitration_losses"],self.wait[p])
                self.stats["held_responses"] += resp[p] and not (sink & (1<<p))
                self.stats["credit_stalls"] += (self.blue and len(self.q[p])==2 and
                                                valid[p] and not store[p] and not bad[p])
            if resp[p] and sink & (1<<p):
                a,d = self.q[p].popleft()
                if measured:
                    self.words[p].update(a.to_bytes(4,"little")+d.to_bytes(32,"little"))
                    self.stats["reads"] += 1
            if p in winners:
                a = addr[p]
                if store[p]:
                    self.mem[a] = payload[p]
                    if measured:
                        self.stats["writes"] += 1
                else:
                    self.q[p].append((a,self.mem[a]))
                if measured:
                    self.banks[a%16] += 1
                    self.clients[p] += 1
            check(len(self.q[p]) <= (2 if self.blue else 1), "credit overflow")
            if measured:
                self.stats["max_buffered"] = max(self.stats["max_buffered"],len(self.q[p]))
        return ready

    def drive(self, traffic, measured=True, sinks=None):
        requests = [deque(q) for q in traffic]
        t = 0
        while any(requests) or any(self.q):
            check(t<10000, "traffic did not drain")
            ready = self.tick([q[0] if q else None for q in requests],
                              sinks[t] if sinks and t<len(sinks) else 7, measured=measured)
            for p in PORTS:
                if ready[p]:
                    requests[p].popleft()
            t += 1

    def prepare(self, values):
        self.drive(streams(1, values), measured=False)

    def result(self):
        result = dict(self.stats)
        result.update({k:self.stats[k] for k in ("reads","writes","held_responses",
                      "credit_stalls","conflicts","faults","cycles")})
        result["completed_bytes"] = 32*(result["reads"]+result["writes"])
        result["bytes_per_cycle"] = round(result["completed_bytes"]/result["cycles"],4)
        result["read_digest"] = [h.hexdigest() for h in self.words]
        result["ideal_issue_floor"] = max([0,*self.banks.values(),*self.clients.values()])
        return result


def scenario(model, name, square128):
    rng = random.Random(SEED)
    if name.startswith("square128_"):
        group = 0 if name=="square128_lds" else 1
        for batch in square128[group]:
            model.prepare(batch)
            model.drive(streams(2*group,[read(a) for a,d in batch]))
        return
    if name == "fault_reset":
        model.prepare([(1,0x1234),(2,0x88)])
        # A valid sibling still commits. No aliasing by 513 or 262143.
        model.tick([(513,11),read(262143),(2,0x99)])
        model.tick([read(1),None,None])
        model.tick([read(2),None,None],sink=0)
        model.tick([None]*3,reset=True)
        model.drive(streams(0,[read(1),read(2)]))
        return
    if name == "stalled_snapshot":
        model.prepare([(0,123),(16,456),(32,789)])
        # Two queued responses target the same bank. Concurrent writers reuse
        # the same addresses while the consumer is stopped for 20 cycles.
        model.drive([[read(a) for a in (0,16,32,0,16,32)],
                     [(a,1000+i) for i,a in enumerate([0,16,32]*12)],[]],
                    sinks=[6]*20)
        model.drive(streams(2,[read(0),read(16),read(32)]),measured=False)
        return
    # Separate client regions keep the payload invariant under reordering.
    n = 128
    if name.startswith("random"):
        n=768
    traffic=[]
    for p in PORTS:
        commands=[]
        for i in range(n):
            if name=="single_128" and p!=0:
                continue
            if name=="hot_bank":
                a = p*128+(i%8)*16+3
            elif name=="skew_banks":
                a = p*128+(i+5*p)%128
            elif name.startswith("random"):
                a = p*128+rng.randrange(128)
            else:
                a = p*128+i
            write = p==1
            if name=="random_stall":
                write = rng.randrange(4)==0
                a = rng.randrange(512)
            commands.append((a,rng.getrandbits(256) if write else None))
        traffic.append(commands)
    used = sorted({a for q in traffic for a,d in q})
    model.prepare([(a,rng.getrandbits(256)) for a in used])
    stalls = [rng.randrange(8) for _ in range(2500)] if name=="random_stall" else None
    model.drive(traffic,sinks=stalls)
    # Outside the timing window, verify final contents at every touched address.
    model.drive(streams(0,[read(a) for a in used]),measured=False)


def generate(path):
    cases = ["square128_lds","square128_dma_pack","single_128","aligned_banks","skew_banks","hot_bank",
             "random_banks","stalled_snapshot","random_stall","fault_reset"]
    square128 = square128_reads()
    rows=[]
    with path.open("w") as f:
        for i,name in enumerate(cases):
            for blue in (0,1):
                if not blue and i>=7:
                    continue
                model=Model(f,i,blue)
                scenario(model,name,square128)
                row=dict(case=name,case_id=i,blue=blue,**model.result())
                if name=="fault_reset":
                    # Two accepted reads are deliberately flushed before retirement.
                    row["reset_cancelled_reads"]=2
                if blue and i<7:
                    red = rows[-1]
                    for k in ("reads","writes","completed_bytes","read_digest","ideal_issue_floor"):
                        check(row[k]==red[k],f"noncomparable {name} {k}")
                    row["ratio_red_over_blue"]=round(red["cycles"]/row["cycles"],6)
                rows.append(row)
    with path.open() as source:
        count=sum(1 for _ in source)
    return rows,count


def verify_trace(path, rows):
    actual={}
    bits=[bin(i).count("1") for i in range(8)]
    with path.open() as f:
        for raw in csv.DictReader(f):
            case,blue,ready,wr,rsp,sink,conflict,fault=map(int,raw.values())
            stat=actual.setdefault((case,blue),Counter())
            stat["cycles"]+=1
            stat["reads"]+=bits[rsp&sink]
            stat["writes"]+=bits[ready&wr]
            stat["conflicts"]+=conflict
            stat["faults"]+=fault
            stat["held_responses"]+=bits[rsp&~sink]
    check(len(actual)==len(rows),"case count")
    for row in rows:
        obs=actual[row["case_id"],row["blue"]]
        check(all(row[k]==v for k,v in obs.items()),f"trace mismatch {row['case']}")
    byname={(r["case"],r["blue"]):r for r in rows}
    for case,red,blue in [("square128_lds",1024,544),("square128_dma_pack",128,80),("single_128",256,129)]:
        check((byname[case,0]["cycles"],byname[case,1]["cycles"])==(red,blue),case)
    check(byname["hot_bank",1]["cycles"]>=384,"violated single-bank floor")
    check(byname["random_stall",1]["max_buffered"]==2 and
          byname["random_stall",1]["credit_stalls"]>10,"missing pressure")
    check(byname["fault_reset",1]["faults"]==1,"fault not seen")


def run(out):
    out=out.resolve()
    out.mkdir(parents=True)
    histories={}
    with tempfile.TemporaryDirectory(dir=out) as d:
        tmp=Path(d)
        vectors=tmp/"vectors.txt"
        rows,n=generate(vectors)
        def execute(label, command, rejection=False):
            p=subprocess.run(command,cwd=tmp,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             text=True,timeout=120)
            (out/(label+".log")).write_text(p.stdout)
            if rejection:
                check(p.returncode!=0 and "_MISMATCH" in p.stdout, f"negative control {label}")
            else:
                check(p.returncode==0, f"{label} failed: {p.stdout[-1000:]}")
            return p.stdout
        execute("iverilog_build",["iverilog","-g2012","-s","memory_tb","-o","test.vvp",*SOURCES])
        execute("verilator_build",["verilator","--binary","--timing","-j","4","-Wall",
                                    "--top-module","memory_tb",*SOURCES])
        for size in (1,17,64,16384):
            execute(f"lint_{size}",["verilator","--lint-only","-Wall","--top-module",
                                     "m16_local_pipe",f"-GBLOCKS={size}",SOURCES[1]])
        for label,command in (("iverilog",["vvp","test.vvp"]),("verilator",["obj_dir/Vmemory_tb"])):
            log=execute(label,command)
            check(f"MEMORY_PASS vectors={n}" in log,"vector replay incomplete")
            trace=tmp/"trace.csv"
            verify_trace(trace,rows)
            histories[label]=sha(trace)
        check(len(set(histories.values()))==1,"simulator disagreement")
        for file in (vectors,trace):
            (out/(file.name+".gz")).write_bytes(gzip.compress(file.read_bytes(),mtime=0))
        for key in ("IGNORE_STALL","FLIP_BIT"):
            execute(key.lower(),["vvp","test.vvp","+"+key],True)
        names=["case","blue","cycles","ideal_issue_floor","reads","writes","completed_bytes",
               "bytes_per_cycle","conflicts","max_arbitration_losses","held_responses",
               "credit_stalls","max_buffered","ratio_red_over_blue"]
        with (out/"results.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,names,extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        sources=[*SOURCES,Path(__file__).resolve(),BASELINE/"program/c00.bin",BASELINE/"input.bin",
                 BASELINE/"shared.bin",BASELINE/"expected.bin"]
        summary=dict(status="PASS",baseline="BASELINE m16_local, held requests",
                     candidate="synchronous split read, two credits per client",
                     rtl_integration="LOCAL_ONLY_NO_NI_NO_MATRIX",hardware_correlation="NOT_RUN",
                     contract="valid/ready to issue; separate ordered read responses",
                     profiles_linted=[1,17,64,16384],scope="local SPM RTL only",measurement="UNMEASURED",
                     seed=SEED,blocks=32,beat_bytes=32,vectors=n,vector_sha256=sha(vectors),
                     trace_sha256=histories,negative_controls=["IGNORE_STALL","FLIP_BIT"],
                     source_sha256={str(path.relative_to(ROOT)):sha(path) for path in sources},
                     cases=rows)
        (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("PASS",n,"vectors,",len(rows),"case variants")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
