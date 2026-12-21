"""Schedule a 2x2 panel's stores at the last update of each accumulator."""
from ..isa import require
from ..kernels import Asm


def generate_stream(task,plan,rotation):
    x,w=task.inputs
    y=task.output
    require(task.op=="mm" and y.rows%32==y.cols%32==0,"stream requires complete 2x2 panels")
    require(plan.mr==plan.nr==2 and plan.stores==4 and plan.window>=2,"stream plan")
    require(type(rotation) is int and 0<=rotation<4,"operand order")
    cores=[Asm(plan) for _ in range(16)]
    m,n=y.m//2,y.n//2
    for i in range(m):
        for j in range(n):
            a=cores[plan.owner(i,j,m,n)]
            # Alternating source rows or columns can distribute requests to
            # different Shared slices. Never change an output's K order.
            rows=[2*i+(r^((rotation&1)&j)) for r in range(2)]
            cols=[2*j+(c^((rotation>>1)&i)) for c in range(2)]
            events=[]
            for k in range(x.n):
                events.extend((x.at(v,k),(k,r)) for r,v in enumerate(rows))
                events.extend((w.at(k,v),(k,2+c)) for c,v in enumerate(cols))
            # The very last B has already been requested when B0 is read.
            # Reserve its token for B1's WAIT. All earlier loads are complete.
            last=(len(events)-1)%plan.window
            tokens=[t for t in range(4) if t!=last]+[last]
            writes=[]
            for (k,v),local in a.loads(events):
                a("LDS",v,local)
                if v<2:
                    continue
                for r,row in enumerate(rows):
                    slot=2*r+v-2
                    a("MMA" if k else "MMA.Z",slot,r,v)
                    if k==x.n-1:
                        t=tokens[len(writes)]
                        a("STS",slot,8+t)
                        a("TDMA_ST",t,8+t,y.at(row,cols[v-2]))
                        writes.append(t)
            for t in writes:
                a("WAIT",t)
    for a in cores:
        a("EXIT")
    return [a.words for a in cores]
