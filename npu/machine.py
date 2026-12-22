"""Independent launch preflight: replay ownership, operand readiness and declared I/O."""
from collections import Counter
from .isa import require, decode, expand, SPEC


def verify(programs, blocks, readable=None, writable=None, outputs=None):
    """Check a kernel launch before sending it to CModel or the timing adapter.

    Access controls are sets of Shared SPM block indices. Inter-core synchronization
    only exists between launches. Within a core, unresolved DMA claims last until WAIT.
    """
    require(len(programs) == 16 and 1 <= blocks <= 65536, "launch dimensions")
    from .panel.isa import collective, validate
    if collective(programs):
        return validate(programs, blocks, readable, writable, outputs)
    written, read, stats = {}, {}, []
    readable = range(blocks) if readable is None else readable
    writable = range(blocks) if writable is None else writable
    for core, program in enumerate(programs):
        local, vlm, acc = set(), set(), set()
        live = {}
        counts = Counter()
        max_pending = 0
        for seq, pc in enumerate(expand(program)):
            name, args = decode(program[pc])
            counts[name] += 1
            d, a, b = (*args, None, None, None)[:3]

            def check(ok, reason):
                require(ok, f"core={core} seq={seq} pc={pc} {name}: {reason}")

            if name in ("TDMA_LD", "TDMA_ST"):
                store = name == "TDMA_ST"
                check(d not in live, "duplicate token")
                check(b < blocks, "Shared bounds")
                for busy_store, loc, addr in live.values():
                    check(a != loc and (b != addr or not (store or busy_store)), "DMA alias")
                if store:
                    check(a in local, "uninitialized local")
                    check(b in writable, "write outside output")
                    check(not (read.get(b,0) & ~(1 << core)), "cross-core WAR")
                    written[b] = written.get(b,0) | 1 << core
                else:
                    check(b in readable, "read outside input")
                    read[b] = read.get(b,0) | 1 << core
                check(not (written.get(b,0) & ~(1 << core)), "cross-core RAW/WAW")
                live[d] = (store,a,b)
                max_pending = max(max_pending,len(live))
            elif name == "WAIT":
                check(d in live, "waiting on idle token")
                store, loc, _ = live.pop(d)
                if not store:
                    local.add(loc)
            elif name in ("LDS","STS","VST"):
                check(all(t[1] != a for t in live.values()), "local DMA pending")
                if name == "LDS":
                    check(a in local, "uninitialized local")
                    vlm.add(d)
                else:
                    check(d in (acc if name == "STS" else vlm), "uninitialized store")
                    local.add(a)
            elif name in ("MMA","MMA.Z","V2ACC"):
                check(a in vlm and (name == "V2ACC" or b in vlm), "uninitialized VLM")
                check(name != "MMA" or d in acc, "uninitialized ACC")
                acc.add(d)
            elif name == "ACC2V":
                check(a in acc, "uninitialized ACC")
                vlm.add(d)
            elif name.startswith("V"):
                if name != "VFIL":
                    check(a in vlm, "uninitialized VLM")
                if "b:v" in SPEC["ops"][name]:
                    check(b in vlm, "uninitialized VLM")
                vlm.add(d)
            elif name == "EXIT":
                check(not live, "undrained tokens")
            elif name != "LOOP":
                raise ValueError(f"unimplemented {name}")
        stats.append(dict(core=core, static=len(program), dynamic=sum(counts.values()), ops=dict(counts),
                          tokens=max_pending, local_blocks=len(local), vlm_slots=len(vlm), acc_slots=len(acc)))
    if outputs is not None:
        require(set(written) == set(outputs), "incomplete output coverage")
    return dict(cores=stats, read_blocks=len(read), written_blocks=len(written),
                dynamic=sum(x["dynamic"] for x in stats), static=sum(x["static"] for x in stats))
