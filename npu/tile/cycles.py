"""Clock-step model of the pipelined GEMM RTL. Runs from ROM alone, no data or trace inputs."""
import argparse
from collections import Counter,defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path
from ..isa import load_programs,expand,decode,require,write_json,sha
from ..machine import verify
from ..tensor import STAGES, K_TILE, ACC_SLOTS

CORE=[7+(i//4)*6+i%4 for i in range(16)]
SLICE=[6,12,18,24,11,17,23,29]
OPPOSITE=(0,2,1,4,3)
NEIGHBOR=(0,-1,1,-6,6)


@dataclass(frozen=True)
class Flit:
    src:int
    dst:int
    token:int
    block:int
    beat:int=0

    def reply(self,beat=0):
        return Flit(self.dst,self.src,self.token,self.block,beat)


def direction(node,dst):
    x,y=node%6,node//6
    u,v=dst%6,dst//6
    if x!=u:
        return 1 if u<x else 2
    if y!=v:
        return 3 if v<y else 4
    return 0


class Plane:
    """Each directed input has depth two. A pop does not create a same-edge credit."""
    def __init__(self):
        self.q={}
        self.start=defaultdict(int)
        self.received=0

    def space(self,node):
        return len(self.q.get((node,0),()))<2

    def step(self,offers,accept):
        grants={}
        for (node,port),q in self.q.items():
            out=direction(node,q[0].dst)
            key=node,out
            delta=(port-self.start[key])%5
            if key not in grants or delta<grants[key][0]:
                grants[key]=(delta,port,q[0])
        pushes={(node,0):f for node,f in offers.items() if self.space(node)}
        take=[]
        egress={}
        for (node,out),(_,port,f) in grants.items():
            if out:
                dest=(node+NEIGHBOR[out],OPPOSITE[out])
                allowed=len(self.q.get(dest,()))<2
                if allowed:
                    pushes[dest]=f
            else:
                allowed=accept(f)
                if allowed:
                    egress[node]=f
            if allowed:
                take.append((node,port))
            self.start[node,out]=(port+int(allowed))%5
        for key in take:
            self.q[key].pop(0)
            if not self.q[key]:
                del self.q[key]
        for key,p in pushes.items():
            self.q.setdefault(key,[]).append(p)
        self.received+=len(egress)
        return {n for n,port in pushes if not port},egress


class Core:
    def __init__(self,node,rom,latency=STAGES):
        self.latency=latency
        self.node=node
        self.instructions=[(pc,*decode(rom[pc])) for pc in expand(rom)]
        self.pos=0
        self.acc_ready=[0]*ACC_SLOTS
        self.complete=set()
        self.queued=[{},{}]
        self.pointer=[0,0]
        self.rr=[0]*16
        self.returning=set()
        self.local=None
        self.incoming=None
        self.out_count=0
        self.log=[]
        self.counts=Counter()

    def grants(self):
        def select(port):
            q=self.queued[port]
            return q[min(q,key=lambda t:(t-self.pointer[port])%4)] if q else None
        return select(0),select(1)

    def memory(self,write):
        # Port order is LSU, NI scatter, NI gather. One service per bank.
        requests=defaultdict(list)
        if self.local is not None and 0 not in self.returning:
            requests[self.local[1]].append(0)
        if self.incoming is not None:
            requests[self.incoming[0].beat*4+self.incoming[1]].append(1)
        if write and self.out_count<4 and 2 not in self.returning:
            requests[write.beat*4+self.out_count].append(2)
        accepted=self.returning
        self.returning=set()
        if any(len(ports)>1 for ports in requests.values()):
            self.counts["conflicts"]+=1
        for bank,ports in requests.items():
            p=min(ports,key=lambda x:(x-self.rr[bank])%3)
            self.rr[bank]=(p+1)%3
            if p==2 or (p==0 and self.local[0]=="LDS"):
                self.returning.add(p)
            else:
                accepted.add(p)
        if 0 in accepted and len(accepted)>1:
            self.counts["overlap"]+=1
        for p in accepted:
            self.counts[("lsu","scatter","gather")[p]]+=1
        return accepted

    def edge(self,cycle,selected,read_sent,write_sent,reply,ack):
        read,write=selected
        mem=self.memory(write)
        # Issue only sees state at the beginning of this edge. Completion on
        # this edge cannot release a wait instruction until the next edge.
        if self.local is None and self.pos<len(self.instructions):
            pc,op,args=self.instructions[self.pos]
            # A result issued at t forwards directly at t+latency. A new MMA.Z
            # needs no seed and retires after every older writer of its slot.
            ready = (self.acc_ready[args[0]] if op in ("MMA","STS") else
                     max(self.acc_ready) if op=="EXIT" else 0)
            if cycle>=ready and (op!="WAIT" or args[0] in self.complete):
                self.log.append((cycle,self.pos,pc,op))
                self.pos+=1
                if op in ("MMA.Z","MMA"):
                    self.acc_ready[args[0]]=cycle+self.latency
                elif op in ("LDS","STS"):
                    self.local=(op,0)
                elif op in ("TDMA_LD","TDMA_ST"):
                    t,_,s=args
                    self.queued[int(op=="TDMA_ST")][t]=Flit(self.node,SLICE[(s^(s>>3))&7],t,s)
                elif op=="WAIT":
                    self.complete.remove(args[0])
                else:
                    require(op in ("LOOP","EXIT"),"opcode outside array profile")
        if 0 in mem:
            name,n=self.local
            self.local=None if n==15 else (name,n+1)
        if 1 in mem:
            pkt,q=self.incoming
            self.incoming=None if q==3 else (pkt,q+1)
            if q==3 and pkt.beat==3:
                self.complete.add(pkt.token)
        if 2 in mem:
            self.out_count+=1
        if reply:
            self.incoming=(reply,0)
        if ack:
            self.complete.add(ack.token)
        if read:
            t=read.token
            self.pointer[0]=(t+int(read_sent))%4
            if read_sent:
                del self.queued[0][t]
        if write:
            t=write.token
            self.pointer[1]=(t+int(write_sent and write.beat==3))%4
            if write_sent:
                self.out_count=0
                if write.beat==3:
                    del self.queued[1][t]
                else:
                    self.queued[1][t]=Flit(write.src,write.dst,t,write.block,write.beat+1)


def simulate(programs,count,blocks,limit=12000,*,descriptor_reference=False):
    from ..panel.isa import collective
    if collective(programs):
        from ..panel.timing import predict, instructions
        require(count==16, "collective requires 16 cores")
        require(not descriptor_reference,"archived descriptor has no native collective")
        info,_ = predict(programs,blocks)
        return instructions(info["cycles"]),info
    require(1<=blocks<=512,"array target Shared capacity")
    require(all(len(prog)<=256 for prog in programs),"array target ROM capacity")
    for prog in programs:
        for word in prog:
            op,args=decode(word)
            if op in ("TDMA_LD","TDMA_ST","LDS","STS"):
                require(args[1]<64,"array target local capacity")
    verify(programs,blocks)
    require(1<=count<=16 and all(len(p)==1 for p in programs[count:]),"disabled core has work")
    # Only the pre-v0.3 descriptor comparison elaborates REFERENCE=1.
    latency=K_TILE if descriptor_reference else STAGES
    cores={n:Core(n,p,latency) for n,p in zip(CORE[:count],programs)}
    read,data,response=Plane(),Plane(),Plane()
    pending={}
    acks={}
    for cycle in range(limit):
        selected={n:c.grants() for n,c in cores.items()}
        reads={n:r for n,(r,_) in selected.items() if r}
        sends={n:w for n,(_,w) in selected.items() if w and cores[n].out_count==4}
        sends.update(pending)

        def data_ready(f):
            if f.dst in cores:
                return cores[f.dst].incoming is None
            return f.beat<3 or f.dst not in acks or response.space(f.dst)

        sr,reqs=read.step(reads,lambda f:f.dst not in pending)
        sw,packets=data.step(sends,data_ready)
        sa,replies=response.step(acks,lambda f:True)
        for n,c in cores.items():
            c.edge(cycle,selected[n],n in sr,n in sw,packets.get(n),replies.get(n))
        for n in sa:
            del acks[n]
        for n in SLICE:
            if n in sw:
                f=pending[n]
                if f.beat==3:
                    del pending[n]
                else:
                    pending[n]=Flit(n,f.dst,f.token,f.block,f.beat+1)
            if n in reqs:
                pending[n]=reqs[n].reply()
            if n in packets and packets[n].beat==3:
                acks[n]=packets[n].reply()
        if all(c.pos==len(c.instructions) for c in cores.values()):
            require(not (pending or acks or read.q or data.q or response.q),"not drained")
            totals=sum((c.counts for c in cores.values()),Counter())
            trace=sorted((tick,i,seq,pc,op) for i,c in enumerate(cores.values()) for tick,seq,pc,op in c.log)
            info=dict(cycles=cycle+1,req=read.received,ack=response.received,data=data.received,issued=len(trace))
            info.update({k:totals[k] for k in ("lsu","scatter","gather","overlap","conflicts")})
            return trace,info
    raise RuntimeError(f"cycle model watchdog ({limit} edges)")


def write(program,blocks,count,out):
    out.mkdir(parents=True)
    programs=load_programs(program)
    trace,info=simulate(programs,count,blocks)
    if "edge" in info:
        from ..panel.timing import predict
        _,events=predict(programs,blocks,trace=True)
        with (out/"panel.csv").open("w",newline="") as f:
            writer=csv.writer(f)
            writer.writerow("cycle,step,a,b,slot,zero,retire,dest,mask,addr,queue,blocked".split(","))
            writer.writerows(events)
    # Predict the retired tag and every valid bit solely from program timing.
    with (out/"matrix.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["cycle","core","seq","acc","stages"])
        issues=[set() for _ in range(count)]
        for tick,c,seq,pc,op in trace:
            if op in ("MMA.Z","MMA"):
                issues[c].add(tick)
        for tick,c,seq,pc,op in trace:
            if op in ("MMA.Z","MMA"):
                dst=decode(programs[c][pc])[1][0]
                edge=tick+STAGES
                mask=sum(1<<k for k in range(STAGES) if edge-k-1 in issues[c])
                w.writerow([edge,c,seq,dst,f"{mask:0{(STAGES+3)//4}x}"])
    with (out/"predicted.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["cycle","core","seq","pc","op"])
        w.writerows(trace)
    write_json(out/"predicted.json",info)
    return info


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cores",type=int,default=16)
    parser.add_argument("--blocks",type=int,default=512)
    args=parser.parse_args()
    print(write(args.program,args.blocks,args.cores,args.output))
