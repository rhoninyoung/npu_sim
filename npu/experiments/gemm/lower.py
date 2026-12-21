"""Experimental GEMM.STREAM lowering. Compiler input is the regular MM Task."""
from dataclasses import dataclass, asdict
from npu.isa import require
from npu.kernels import standalone

PEAK = 16*16*16*16*2
@dataclass(frozen=True)
class Schedule:
    m: int
    n: int
    k: int
    dtype: str
    rows: int
    cols: int

    def __post_init__(self):
        m,n,k,r,c=self.m,self.n,self.k,self.rows,self.cols
        require(self.dtype in ('fp16','bf16'), 'precision')
        require(all(type(x) is int and 0<x<65536 for x in (m,n,k)), 'dimensions')
        require((r in (1,2,4) and c in (1,2,4)) or r==c==6, 'panel')
        require(m%(64*r)==n%(64*c)==k%16==0, 'tail')
        require(k>=(128 if r==6 else 4*r*c), 'drain cannot keep up')
        require(2*max(m,n)*k + m*n <= 65536*256, 'slice overflow')

    def word(self):
        code={1:0,2:1,4:2,6:3}
        return (0xd6<<56 | code[self.rows]<<51 | code[self.cols]<<49
                | (self.dtype=='bf16')<<48 | self.m<<32 | self.n<<16 | self.k)

    def stats(self):
        m,n,k,r,c=self.m,self.n,self.k,self.rows,self.cols
        wy,wx=m//(64*r),n//(64*c)
        fill=15 if r==c and r>=4 else 4*max(r,c)+7
        useful=2*m*n*k//PEAK
        scheduled=wy*wx*k*(36 if r==6 else 16)//16
        # 6x6 overlaps the first half with compute. Last 18 slots start
        # 18 cycles before the end, slot 18 retires 16 cycles later.
        drain=72 if r==6 else 4*r*c+2
        total=1+fill+scheduled+drain
        return dict(**asdict(self),command=f'{self.word():016x}',wave_rows=wy,wave_cols=wx,
                    fill=fill,ideal_compute=useful,scheduled=scheduled,drain=drain,
                    read_bytes=2*k*(m*wx+n*wy),write_bytes=2*m*n,predicted=total)

def candidates(task,dtype):
    require(task.op=='mm' and len(task.inputs)==2 and all(len(x.shape)==2 for x in task.inputs),'MM only')
    (m,k),(k2,n)=(x.shape for x in task.inputs)
    require(k2==k and task==standalone('mm',[(m,k),(k,n)]),'requires packed A|B|C')
    plans=[]
    for r in (1,2,4,6):
        for c in (1,2,4,6):
            try:
                plans.append(Schedule(m,n,k,dtype,r,c))
            except ValueError:
                continue
    require(plans,'no legal stream schedule')
    return sorted(plans,key=lambda p:(p.stats()['predicted'],p.stats()['read_bytes'],p.word()))

def lower(task,dtype):
    return candidates(task,dtype)[0]
