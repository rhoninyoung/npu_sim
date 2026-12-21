"""Experimental WAIT.M. Keep the production V0.2 assembler unmodified."""
from npu import isa,machine

OP=4


def encode(mask):
    isa.require(type(mask) is int and 1<=mask<=15,"WAIT.M nonempty 4-bit mask")
    return OP<<56 | mask<<48


def decode(w):
    mask=(w>>48)&15
    isa.require(encode(mask)==w,"WAIT.M reserved bits or opcode")
    return mask


def join(words,positions,live,loop_pcs):
    """One proposed group. Its positions must be contiguous and outside loops."""
    isa.require(2<=len(positions)<=4 and positions==list(range(positions[0],positions[0]+len(positions)))
                and 0<=positions[0] and positions[-1]<len(words),"nonadjacent WAIT")
    mask=0
    for pc in positions:
        isa.require(pc not in loop_pcs,"WAIT.M touches LOOP")
        name,args=isa.decode(words[pc])
        isa.require(name=="WAIT","crossed another instruction")
        bit=1<<args[0]
        isa.require(not(mask&bit),"repeated WAIT")
        isa.require(live&bit,"idle WAIT")
        mask|=bit
    return encode(mask)


def fold(words):
    loops=set()
    before={}
    live=0
    for pc in isa.expand(words):
        name,args=isa.decode(words[pc])
        before[pc]=live
        if name=="LOOP":
            loops.update(range(pc,pc+args[1]+1))
        if name in ("TDMA_LD","TDMA_ST"):
            bit=1<<args[0]
            isa.require(not(live&bit),"token occupied")
            live|=bit
        if name=="WAIT":
            bit=1<<args[0]
            isa.require(live&bit,"idle or duplicate WAIT")
            live^=bit
    isa.require(live==0,"undrained")
    result=[]
    pc=0
    while pc<len(words):
        end=pc
        while end<len(words) and end not in loops and words[end]>>56==3:
            end+=1
        if end-pc>=2:
            result.append(join(words,list(range(pc,end)),before[pc],loops))
            pc=end
        else:
            result.append(words[pc])
            pc+=1
    return result


def lower(words):
    """Canonical increasing-token expansion for CModel. Preserve LOOP span."""
    out=[]
    loop_end=0
    for pc,w in enumerate(words):
        if w>>56==OP:
            isa.require(pc>=loop_end,"WAIT.M inside LOOP")
            mask=decode(w)
            out.extend(isa.encode("WAIT",i) for i in range(4) if (mask>>i)&1)
        else:
            name,args=isa.decode(w)
            if name=="LOOP":
                loop_end=pc+1+args[1]
            out.append(w)
        isa.require(len(out)<=isa.MAX_STATIC,"macro expansion exceeds reference ROM")
    next(isa.expand(out))
    return out


def expand_verified(candidate,blocks):
    programs=[lower(p) for p in candidate]
    machine.verify(programs,blocks)
    return programs


def transform(programs,blocks):
    original=machine.verify(programs,blocks)
    candidate=[fold(p) for p in programs]
    replay=expand_verified(candidate,blocks)
    masks=[decode(w) for p in candidate for w in p if w>>56==OP]
    removed=sum(bin(mask).count("1")-1 for mask in masks)
    isa.require(sum(map(len,candidate))+removed==original["static"],"static delta")
    # A changed word is never in a LOOP body. Its dynamic weight is exactly one.
    return candidate,replay,dict(static=original["static"],dynamic=original["dynamic"],
                                 masks=len(masks),saved=removed,
                                 compact_static=original["static"]-removed,
                                 compact_dynamic=original["dynamic"]-removed)
