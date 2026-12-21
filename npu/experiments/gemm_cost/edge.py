"""Reserve individual directed 128B links; verify every bank read in RTL.
This is a static circuit/calendar model, not timing from m16_xy's packet FIFOs.
"""
import csv,json,subprocess
from collections import deque,Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .run import OUT,REPORT,SRC
from npu.isa import sha,write_json,require

# Interior coordinates 0..3. Border -1,4. XY is the original unicast mode.
# In the scheduled mode, taps and statically selected extra turns are allowed.
def paths(z,overlap):
    y,x=divmod(z,4)
    if x==0: return [(0,y),(-1,y)]
    if x==3: return [(3,y),(4,y)]
    if x==1:
        if overlap and y==1:
            return [(1,1),(1,2),(0,2),(0,1),(-1,1)]
        return [(1,y),(0,y),(-1,y)]
    if overlap:
        return [(2,j) for j in range(y,-2,-1)]+[(3,-1)]+[(4,j) for j in range(-1,y+1)]
    return [(2,y),(3,y),(4,y)]

def route(d):
    p=json.loads((d/'pass.json').read_text())
    rows=list(csv.DictReader((d/'full.csv').open()))
    require(all(int(t['tick'])==i and t['fire']=='1' for i,t in enumerate(rows)),'non-contiguous')
    last_rd=max(int(t['tick']) for t in rows if int(t['rd']))+6
    # A reservation uses the input of the receiving register at t+hop.
    # Packed bit vectors avoid allocating a Python object for every 1 Kbit flit.
    used=Counter()
    def lane(u,v):
        x,y=u; a,b=v
        require(abs(x-a)+abs(y-b)==1 and all(-1<=i<=4 for i in (x,y,a,b)),'bad hop')
        return 1<<(((y+1)*6+x+1)*4+{(1,0):0,(-1,0):1,(0,1):2,(0,-1):3}[a-x,b-y])
    def reserve(t,bit):
        require(not (used[t]&bit),'directed link collision')
        used[t]|=bit
    inputs=[[],[]]
    for y in range(4):
        inputs[0]+=[(x+1,lane((x-1,y),(x,y))) for x in range(4)]
    for x,y in enumerate((1,2,0,3)):
        inputs[1]+=[(4-j,lane((j+1,y),(j,y))) for j in range(3,x-1,-1)]
        for j in range(4):
            if j!=y:
                inputs[1].append((4-x+abs(j-y),lane((x,j+(1 if j<y else -1)),(x,j))))
    hops_in=0
    for t,row in enumerate(rows):
        for h,mask in enumerate((15,240)):
            if int(row['rd'])&mask:
                for delta,l in inputs[h]: reserve(t+delta,l)
                hops_in+=len(inputs[h])
    queue=[deque() for _ in range(16)]
    routes={}
    for z in range(16):
        for active in (True,False):
            path=paths(z,active)
            routes[z,active]=[lane(a,b) for a,b in zip(path,path[1:])]
    n,m=p['n'],p['m']
    dsts=set()
    writes=Counter()
    end=-1; sent=hops_out=0; t=0
    golden=(SRC/d.name/'golden.bin').read_bytes()
    local=(d/'full.bin').read_bytes()
    base=2*(m+n)*p['k']
    out=bytearray(local[:base])+bytearray(m*n*2)
    # Physical C slice y or y+4. Each bank receives at most one write per
    # cycle; one read on the opposite directed link may be concurrent.
    with (d/'reads.txt').open('w') as f:
        while sent<m*n//64:
            require(t<10*len(rows)+1000,'drain timeout')
            slot=int(rows[t]['dest']) if t<len(rows) else -1
            chosen=[-1]*16
            if slot>=0:
                for q in queue:q.extend(range(slot*4,slot*4+4))
            else:
                # Rotate priority. Only grant when the entire path and sink
                # are free. No speculative dequeue or intermediate queue.
                for h in range(16):
                    z=(h+t)%16
                    if not queue[z]: continue
                    y,x=divmod(z,4)
                    route=routes[z,t<last_rd]
                    dst=y+4*(x//2)
                    finish=t+len(route)
                    if writes[finish]&(1<<dst):continue
                    if any(used[t+j]&l for j,l in enumerate(route,1)):continue
                    for j,l in enumerate(route,1):reserve(t+j,l)
                    writes[finish]|=1<<dst
                    a=queue[z].popleft()
                    chosen[z]=a
                    i,j=divmod(a//4,n//64)
                    adr=((4*i+y)*(n//16)+(4*j+x))*4+a%4
                    require(adr not in dsts,'duplicate')
                    dsts.add(adr)
                    offset=base+128*adr
                    out[offset:offset+128]=local[offset:offset+128]
                    end=max(end,finish)
                    sent+=1;hops_out+=len(route)
            f.write(' '.join(map(str,chosen))+'\n')
            t+=1
    require(out==golden and len(dsts)==m*n//64,'C mapping')
    require(sum(bin(v).count('1') for v in used.values())==hops_in+hops_out,'reservation accounting')
    v=json.loads(subprocess.check_output([OUT/'build/Vlean',p['word'],SRC/d.name/'input.bin',d/'copy.bin',
                        d/'replay.csv','0',d/'reads.txt']))
    require(sha(d/'copy.bin')==p['sha'] and all(v[k]==val for k,val in p['rtl'].items()) and sha(d/'replay.csv')==sha(d/'full.csv'),'RTL divergence')
    result=dict(case=d.name,m=m,n=n,k=p['k'],panel=f"{p['r']}x{p['c']}",ideal=p['ideal'],
            local=p['cycles'],local_pct=round(p['ideal']*100/p['cycles'],3),
            edge=end+1,edge_pct=round(p['ideal']*100/(end+1),3),extra=end+1-p['cycles'],
            launch_to_issue=v['first_issue'],shared_input_B=v['read_beats']*128,output_B=sent*128,
            multicast_hop_B=hops_in*128,return_hop_B=hops_out*128,
            peak_edge_stores=max(bin(x).count('1') for x in writes.values()),
            A_B_bus_bit_flips=v['read_port_bit_flips'],edge_90=(end+1)*90<=100*p['ideal'],
            local_90=p['cycles']*90<=100*p['ideal'],sha256=p['sha'])
    write_json(d/'edge.json',result)
    print(d.name,p['cycles'],end+1,result['edge_pct'],flush=True)
    return result
if __name__=='__main__':
    dirs=sorted(p.parent for p in OUT.glob('*/pass.json'))
    require(len(dirs)==24,'cases')
    with ThreadPoolExecutor(3) as pool: data=list(pool.map(route,dirs))
    with (REPORT/'profile.csv').open('w',newline='') as f:
        tab=csv.DictWriter(f,fieldnames=data[0])
        tab.writeheader();tab.writerows(data)
    print(len(data),sum(x['local_90'] for x in data),sum(x['edge_90'] for x in data))
