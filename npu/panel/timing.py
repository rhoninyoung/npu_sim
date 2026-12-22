"""Native collective from ROM. Independent release/feedback and FIFO calendars."""
from collections import Counter
from ..isa import decode, require
from ..tensor import STAGES, MAC_PER_TILE
from .isa import dimensions, validate

PEAK = 16*MAC_PER_TILE


def predict(programs, blocks=65536, pause=0, trace=False):
    validate(programs,blocks)
    require(pause == 0 or pause >= 2, "stall period")
    _, (m,n,k) = decode(programs[0][0])
    y,x,q = dimensions(m,n,k)
    # Each row of A and column of B arrives in four beats. Rank by
    # latest arrival across the sixteen core routes, then by tile id.
    order = sorted((max(8+4*i,10+4*j),i,j) for i in range(4) for j in range(4))
    start = max(ready-rank for rank,(ready,_,_) in enumerate(order))
    # A full panel drains 16 groups at two beats each. With Q >= 2 the
    # intervening K steps already give the FIFO at least 32 enabled edges.
    period = max(STAGES,32 if q == 1 else 0)
    ra,rb,issues,stores,returns = {},{},{},{},{}
    progress = [0]*(x*y)
    delta = Counter()
    t = free = 0
    for row in range(0,y,4):
        for col in range(0,x,4):
            for h in range(q):
                for j in range(4*min(y-row,4)):
                    ra[t+j] = ((row+j//4)*q+h)*4+j%4
                for j in range(4*min(x-col,4)):
                    rb[t+j] = (h*x+col)*4+j
                for rank,(_,i,j) in enumerate(order):
                    # Keep the original slot on a partial panel so the
                    # next K step sees the same group on the bypass edge.
                    if row+i>=y or col+j>=x:
                        continue
                    group = (row+i)*x+col+j
                    tick = t+start+rank
                    require(progress[group]==h, "K sequence")
                    progress[group] += 1
                    issues[tick] = (group,int(h==0))
                    if h+1 != q:
                        continue
                    arrival = tick+STAGES
                    stores[arrival] = group
                    send = max(free,arrival+1)
                    free = send+2
                    delta[arrival+1] += 1
                    delta[free] -= 1
                    for beat in (0,1):
                        returns[send+beat+2] = (65535,4*group+2*beat)
                t += period
    require(progress == [q]*(x*y), "coverage")
    last = max(returns)
    wall = tick = level = high = full = longest = run = 0
    local = active = stalls = 0
    rows = []
    while tick<=last:
        # The panel calendar advances only on enabled edges. EXIT is
        # issued by the core on the wall clock after the last edge write.
        step = not (pause and wall and wall%pause==0)
        if step:
            u = tick
            run = run+1 if u in issues else 0
            longest = max(longest,run)
            active += (u in issues)-(u-STAGES in issues)
            full += active==STAGES
            if u in stores:
                local = wall+1
        else:
            u = -1
            stalls += 1
        if trace:
            rows.append((wall,int(step),ra.get(u,-1),rb.get(u,-1),*issues.get(u,(-1,0)),
                         65535 if u-STAGES in issues else 0,stores.get(u,-1),
                         *returns.get(u,(0,-1)),level))
        high = max(high,level)
        wall += 1
        if step:
            tick += 1
            level += delta[tick]
    require(high<=16 and level==active==0, "FIFO or pipeline drain")
    if trace:
        rows.append((wall,1,-1,-1,-1,0,0,-1,0,-1,0))
    reads = 4*(len(ra)+len(rb))
    writes = 64*x*y
    result = dict(cycles=wall+1, edge=wall, local=local, drain=wall-local, stalls=stalls,
                  max_queue=high, full_pipeline=full, longest_issue=longest,
                  issues=len(issues), read_beats=reads, write_beats=writes,
                  dynamic=32, critical_core=0, transactions=(reads+writes)//4,
                  wait_cycles=0, bytes=(reads+writes)*128,
                  useful_pct=100*m*n*k/(PEAK*(wall+1)), ideal=m*n*k/PEAK,
                  placement="panel", fabric="reserved row/column and dual C subbanks")
    return result, rows


def instructions(cycles):
    return [(tick,z,pc,pc,op) for pc,(tick,op) in enumerate(((0,"MMA.PANEL"),(cycles-1,"EXIT")))
            for z in range(16)]
