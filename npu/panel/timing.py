"""Native collective from ROM. Independent release/feedback and FIFO calendars."""
from collections import Counter
from ..isa import decode, require
from ..tensor import STAGES, MAC_PER_TILE
from .isa import dimensions, validate

CHECK_CYCLES = 8  # head, six bounds stages (including EXIT vote), decision
COMMAND_STAGES = 4  # address, slot and tag pipeline advances together
PEAK = 16*MAC_PER_TILE


def geometry(y,x,q,*,joint=True):
    """Pad each axis minimally, preferring shorter recurrence on ties."""
    def best(length,limit):
        return min(range(4,limit+1), key=lambda d: (-length % d,d))
    if q==1:
        return 4,4,32
    if q==2 and 4 in (y,x):
        r=c=4
    else:
        r=best(y,6)
        c=best(x,min(6,30//r))
    # Round up only if another whole panel can exploit the VLM ring.
    count=r*c
    period=STAGES
    if y*x>STAGES//count*count and count in (16,25):
        period=(STAGES+count-1)//count*count
    # Transposing a rectangle preserves its feedback period and FIFO
    # budget. Keep the prior order on ties to avoid changing egress.
    if joint and r!=c:
        def batches(a,b):
            panels=((y+a-1)//a)*((x+b-1)//b)
            return 1+(panels-1)//(period//count)
        if batches(c,r)<batches(r,c):
            r,c=c,r
    return r,c,period


def calendar(y,x,r,c,period):
    # Last multicast arrival determines the earliest legal consumer.
    order = sorted((max(8+4*i,10+4*j),i,j) for i in range(r) for j in range(c))
    start = max(ready-rank for rank,(ready,_,_) in enumerate(order))
    free = 0 if max(y,x)<=3 else start
    entries=[]
    for rank,(ready,i,j) in enumerate(order):
        if i>=y or j>=x:
            continue
        tick=max(ready,free) if max(y,x)<=3 else start+rank
        # The next period can start overwriting the oldest tile as early
        # as the first route hop. Rule out both stale reads and collisions.
        for size,index in ((r,i),(c,j)):
            next_write=8-size+index
            require(next_write>=size or tick<period+4*next_write+1, "cache overwrite")
        entries.append((tick,i,j))
        free=tick+1
    require(free-entries[0][0]<=period,"issue overlap")
    return entries


def predict(programs, blocks=65536, pause=0, trace=False, *, return_bytes=256, joint=True):
    validate(programs,blocks)
    require(return_bytes in (128,256),"native return port")
    beats=512//return_bytes
    require(pause == 0 or pause >= 2, "stall period")
    _, (m,n,k) = decode(programs[0][0])
    y,x,q = dimensions(m,n,k)
    r,c,period = geometry(y,x,q,joint=joint)
    span = r*c if q>1 else period
    order = calendar(y,x,r,c,span)
    windows = period//span
    require(q==1 or 0<=period-STAGES<=16,"VLM feedback capacity")
    ra,rb,issues,stores,returns = {},{},{},{},{}
    progress = [0]*(x*y)
    delta = Counter()
    t = COMMAND_STAGES
    panels = [(row,col) for row in range(0,y,r) for col in range(0,x,c)]
    for base in range(0,len(panels),windows):
        for h in range(q):
            for panel,(row,col) in enumerate(panels[base:base+windows]):
                t0=t+span*panel
                for j in range(4*min(y-row,r)):
                    ra[t0+j] = ((row+j//4)*q+h)*4+j%4
                for j in range(4*min(x-col,c)):
                    rb[t0+j] = (h*x+col)*4+j
                for offset,i,j in order:
                    # Keep the original slot on a partial panel so the
                    # next K step sees the same group on the bypass edge.
                    if row+i>=y or col+j>=x:
                        continue
                    group = (row+i)*x+col+j
                    tick = t0+offset
                    require(progress[group]==h, "K sequence")
                    require(tick not in issues and (h==0 or issues[tick-period][0]==group),
                            "feedback identity")
                    progress[group] += 1
                    issues[tick] = (group,int(h==0))
                    if h+1 != q:
                        continue
                    arrival = tick+STAGES
                    stores[arrival] = group
            t += period
    require(progress == [q]*(x*y), "coverage")
    # Independent service calendar in enabled clocks. Entry j cannot
    # be recycled until its last beat has left the FIFO. A full queue
    # delays all future producers, but never delays the egress itself.
    released,blocked=[],set()
    free=0
    for arrival,group in stores.items():
        actual=arrival+len(blocked)
        if len(released)>=16 and actual<released[-16]:
            blocked.update(range(actual,released[-16]))
            actual=released[-16]
        send=max(free,actual+1)
        free=send+beats
        released.append(free)
        delta[actual+1]+=1
        delta[free]-=1
        for beat in range(beats):
            returns[send+beat+2]=(65535,4*group+beat*(return_bytes//128))
    last = max(returns)
    wall = CHECK_CYCLES
    tick = level = high = full = longest = run = 0
    local = active = stalls = producer = 0
    rows = [(i,1,-1,-1,-1,0,0,-1,0,-1,0,0) for i in range(wall)] if trace else []
    while tick<=last:
        # The panel calendar advances only on enabled edges. EXIT is
        # issued by the core on the wall clock after the last edge write.
        step = not (pause and wall > CHECK_CYCLES and wall%pause==0)
        pressure=step and tick in blocked
        if step and not pressure:
            u = producer
            producer += 1
            run = run+1 if u in issues else 0
            longest = max(longest,run)
            active += (u in issues)-(u-STAGES in issues)
            full += active==STAGES
            if u in stores:
                local = wall+1
        else:
            u = -1
            stalls += not step
            if pressure:
                run=0
        if trace:
            rows.append((wall,int(step),ra.get(u,-1),rb.get(u,-1),*issues.get(u,(-1,0)),
                         65535 if u-STAGES in issues else 0,stores.get(u,-1),
                         *returns.get(tick if step else -1,(0,-1)),level,int(pressure)))
        high = max(high,level)
        wall += 1
        if step:
            tick += 1
            level += delta[tick]
    require(high<=16 and level==active==0, "FIFO or pipeline drain")
    if trace:
        rows.append((wall,1,-1,-1,-1,0,0,-1,0,-1,0,0))
    reads = 4*(len(ra)+len(rb))
    writes = 64*x*y
    result = dict(cycles=wall+1, edge=wall, local=local, drain=wall-local, stalls=stalls,
                  panel_rows=r, panel_cols=c, panels_per_window=windows, tile_latency=STAGES,
                  period=period, vlm_feedback=period-STAGES if q>1 else 0,
                  return_bytes=return_bytes, backpressure=len(blocked),
                  max_queue=high, full_pipeline=full, longest_issue=longest,
                  issues=len(issues), read_beats=reads, write_beats=writes,
                  dynamic=32, critical_core=0, transactions=(reads+writes)//4,
                  wait_cycles=0, bytes=(reads+writes)*128,
                  useful_pct=100*m*n*k/(PEAK*(wall+1)), ideal=m*n*k/PEAK,
                  placement="panel", fabric="reserved row/column and dual C subbanks")
    return result, rows


def instructions(cycles):
    return [(tick,z,pc,pc,op) for pc,(tick,op) in enumerate(((CHECK_CYCLES,"MMA.PANEL"),(cycles-1,"EXIT")))
            for z in range(16)]
