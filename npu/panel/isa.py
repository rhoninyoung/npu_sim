"""Collective ROM contract. Importable by the framework-free AOT runtime."""
from ..isa import encode, decode, require

OP = 0xd8


def dimensions(m,n,k):
    require(0 < m < 65536 and 0 < n < 65536 and 0 < k < 65536 and
            m % 64 == n % 64 == 0, "MMA.PANEL requires positive M64 N64 and K")
    y,x,q = m//64, n//64, (k+15)//16
    # Each slice stores one side of the input and two C tiles per group.
    # Check the busier side as well as the 8-bit group index limit.
    require(y*x <= 256 and max(y,x)*q+2*y*x <= 8192, "MMA.PANEL slice capacity")
    return y,x,q


def eligible(task):
    if task.op != "mm":
        return False
    a,b = task.inputs
    if (a.base,b.base,task.output.base) != (0,a.size,a.size+b.size):
        return False
    try:
        dimensions(a.rows,b.cols,a.cols)
    except ValueError:
        return False
    return True


def program(task):
    require(eligible(task), "ineligible collective")
    a,b = task.inputs
    return [[encode("MMA.PANEL",a.rows,b.cols,a.cols), encode("EXIT")] for _ in range(16)]


def collective(programs):
    # One vote is enough to require validation. A missing vote from core 0
    # must not dispatch the remaining cores as independent scalar programs.
    return any(p and p[0] >> 56 == OP for p in programs)


def validate(programs, blocks, readable=None, writable=None, outputs=None):
    require(len(programs)==16 and all(len(p)==2 and p[0]==programs[0][0] and
            p[1]==encode("EXIT") for p in programs), "MMA.PANEL rendezvous")
    op, shape = decode(programs[0][0])
    require(op=="MMA.PANEL", "collective opcode")
    y,x,q = dimensions(*shape)
    base = (y+x)*4*q
    end = base+16*y*x
    require(end <= blocks <= 65536, "MMA.PANEL Shared bounds")
    inputs, results = set(range(base)), set(range(base,end))
    require(readable is None or inputs.issubset(readable), "MMA.PANEL input ownership")
    require(writable is None or results.issubset(writable), "MMA.PANEL output ownership")
    require(outputs is None or results==set(outputs), "MMA.PANEL output coverage")
    return dict(static=32, dynamic=32, read_blocks=base, written_blocks=end-base,
                cores=[dict(core=z, static=2, dynamic=2, ops={"MMA.PANEL":1,"EXIT":1},
                            tokens=0, local_blocks=0, vlm_slots=0, acc_slots=0)
                       for z in range(16)])
