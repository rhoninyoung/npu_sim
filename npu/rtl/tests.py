"""NPU control regressions. Legal and malformed ROMs exercise the same DUT."""
from pathlib import Path
import argparse
import json
import random
import sys

if __package__:
    from . import check
else:
    import check

isa = check.isa
encode = isa.encode
require = isa.require
EXIT = encode("EXIT")


def decoder_oracle(word):
    """Independent logical masks from assembly operand roles, not RTL shifts."""
    try:
        name, args = isa.decode(word)
    except ValueError:
        return (1,0,0,0,0,0,0)
    d, a, b = (args + (0,0,0))[:3]
    vr = vw = ar = aw = 0
    read = int(name in ("TDMA_ST","LDS"))
    write = int(name in ("VST","STS"))
    if name == "LDS":
        vw = 1 << d
    elif name == "STS":
        ar = 1 << d
    elif name == "VST":
        vr = 1 << d
    elif name in ("MMA.Z","MMA"):
        aw = 1 << d
        ar = aw if name == "MMA" else 0
        vr = (1 << a) | (1 << b)
    elif name == "ACC2V":
        ar, vw = 1 << a, 1 << d
    elif name == "V2ACC":
        vr, aw = 1 << a, 1 << d
    elif name.startswith("V"):
        vw = 1 << d
        if name != "VFIL":
            vr = 1 << a
        if "b:v" in isa.OPS[name]:
            vr |= 1 << b
    return 0,vr,vw,ar,aw,read,write


def decode_tests(dest, sim):
    dest.mkdir()
    rng = random.Random(0x1602)
    words = {op << 56 for op in range(256)}
    for name, (_, *params) in isa.OPS.items():
        bounds = [isa.SPEC["limits"][p.split(":")[1]] for p in params]
        for side in (0,1):
            word = encode(name, *(b[side] for b in bounds))
            words.add(word)
            words.update(word ^ (1 << bit) for bit in range(64))
        for _ in range(50):
            words.add(encode(name, *(rng.randint(lo,hi) for lo,hi in bounds)))
    illegal = 0
    with (dest / "decode.txt").open("w") as out:
        for w in sorted(words):
            masks = decoder_oracle(w)
            illegal += masks[0]
            out.write(" ".join(f"{x:x}" for x in (w,*masks))+"\n")
    result = check.invoke(check.compile_tb(sim,"decode_tb",dest),dest,"decode.log")
    require(f"DECODE_PASS rows={len(words)}" in result, "decode vectors truncated")
    return dict(valid=len(words)-illegal, illegal=illegal, opcodes=len(isa.OPS))


def parallel(c):
    # Four tokens to the same Shared source. Variable core timing and release order.
    order = [3,1,2,0] if c % 2 else [0,3,1,2]
    prog = [encode("TDMA_LD",t,16383-t,65535) for t in range(4)]
    prog += [encode("WAIT",t) for t in order]
    prog += [
        encode("LDS",15,16383), encode("LDS",14,16382), encode("VFIL",0,0xFFFFFFFF),
        encode("V2ACC",0,0), encode("MMA.Z",7,15,14),
        encode("LOOP",2+c%5,2), encode("MMA",7,15,14), encode("MMA",0,14,15),
        encode("LOOP",3,1), encode("ACC2V",1,7),
    ]
    for name in ("VADD","VSUB","VMUL","VMAX","VMIN"):
        prog.append(encode(name,1,1,0))
    for name in ("VEXP","VRCP","VRSQRT","VTRANS","VROUND","VROW","VCOL"):
        prog.append(encode(name,1,1))
    for name in ("VRSUM","VRMAX","VZERO_TAIL"):
        prog.append(encode(name,1,1,c+1))
    prog += [
        encode("VST",1,0), encode("STS",7,1), encode("TDMA_ST",0,0,c),
        encode("TDMA_ST",1,1,c+16), encode("WAIT",1), encode("WAIT",0),
        encode("LOOP",2,3), encode("TDMA_LD",2,0,c), encode("WAIT",2), encode("LDS",0,0),
        EXIT,
    ]
    return prog


def bad_programs():
    ld = encode("TDMA_LD",0,0,0)
    st = encode("TDMA_ST",1,1,0)
    fill = encode("VFIL",0,0)
    wait = encode("WAIT",0)
    initialized = [fill,encode("VST",0,1)]
    yield "unknown",3,[0,EXIT]
    yield "waitall",3,[0x03ff000000000000,EXIT]
    yield "reserved",3,[EXIT | 1]
    yield "invalid_slot",3,[encode("LDS",0,0) | (1<<52),EXIT]
    yield "repeat_one",3,[0x4000000000010001,fill,EXIT]
    yield "zero_span",3,[0x4000000000020000,fill,EXIT]
    yield "early_exit",4,[EXIT,EXIT]
    yield "missing_exit",4,[fill]
    yield "exit_in_body",4,[encode("LOOP",2,2),fill,EXIT]
    yield "nested",4,[encode("LOOP",2,2),encode("LOOP",2,1),fill,EXIT]
    yield "pc_wrap",4,[fill,encode("LOOP",2,65535),EXIT]
    yield "shared_range",6,[encode("TDMA_LD",0,0,8),wait,EXIT]
    yield "idle_wait",7,[wait,EXIT]
    yield "duplicate_token",7,[ld,encode("TDMA_LD",0,1,1),EXIT]
    yield "undrained",7,[ld,EXIT]
    yield "second_iteration_invalid",7,[ld,encode("LOOP",2,1),wait,EXIT]
    yield "pending_local_dma",8,[ld,encode("TDMA_LD",1,0,1),EXIT]
    yield "pending_lds",8,[ld,encode("LDS",0,0),EXIT]
    yield "pending_vst",8,[fill,ld,encode("VST",0,0),EXIT]
    yield "pending_sts",8,[fill,encode("V2ACC",0,0),ld,encode("STS",0,0),EXIT]
    yield "pending_shared_war",8,initialized+[ld,st,EXIT]
    yield "pending_shared_raw",8,initialized+[st,ld,EXIT]
    yield "pending_shared_waw",8,initialized+[encode("VST",0,0),st,encode("TDMA_ST",0,0,0),EXIT]
    yield "uninit_store",9,[st,EXIT]
    yield "uninit_local",9,[encode("LDS",0,0),EXIT]
    yield "uninit_vst",9,[encode("VST",0,0),EXIT]
    yield "uninit_v",9,[encode("VADD",0,0,0),EXIT]
    yield "uninit_vb",9,[fill,encode("VMAX",1,0,1),EXIT]
    yield "uninit_acc",9,[fill,encode("MMA",0,0,0),EXIT]
    yield "uninit_convert",9,[encode("ACC2V",0,0),EXIT]


def replay_tests(dest,sim,long_test):
    dest.mkdir()
    command = check.compile_tb(sim,"replay_tb",dest)
    # Compiled binaries are reused. Preserve each ROM and log under its own directory.
    def run(name, programs, blocks=65536, seed=1):
        run_dir = dest / name
        run_dir.mkdir()
        runtime = command.copy()
        runtime[-1] = str(dest / command[-1])
        return check.replay(programs,run_dir,runtime,blocks,seed)

    programs = [parallel(c) for c in range(16)]
    require({isa.decode(w)[0] for pr in programs for w in pr} == set(isa.OPS)-{"MMA.PANEL"}, "noncollective opcode coverage")
    stress = [run(f"seed{seed}",programs,seed=seed) for seed in (1,49,211,997)]
    require(len({row["trace_sha256"] for row in stress}) == 1, "stall schedule changed issue order")
    for key in ("wait_stall","operand_stall","sink_stall"):
        require(all(row[key]>0 for row in stress), f"no {key}")
    require(len({row["cycles"] for row in stress})>1, "insufficient timing variation")
    # The decoder recognizes D8. This standalone controller cannot guarantee
    # simultaneous acceptance or observe the last edge store. Never report PASS.
    panel = [[encode("MMA.PANEL",64,64,16),EXIT] for _ in range(16)]
    check.machine.verify(panel,24)
    try:
        run("collective",panel,blocks=24,seed=32771)
    except ValueError:
        folder=dest/"collective"
        log=(folder/"replay.log").read_text()
        require("TRAP mask=ffff" in log and log.count("cause=3")==16 and
                "REPLAY_PASS" not in log, "standalone D8 rejection")
        require(len((folder/"timeline.csv").read_text().splitlines())==1,"partial D8 issue")
    else:
        raise ValueError("unqualified D8 PASS")
    idle = [[EXIT] for _ in range(15)]
    traps = {}
    for label, cause, bad in bad_programs():
        try:
            run(label, [bad]+idle, blocks=8)
        except ValueError:
            log = (dest / label / "replay.log").read_text()
            require("TRAP mask=0001" in log and f"cause={cause}" in log, f"wrong trap {label}: {log}")
            traps[label] = cause
        else:
            raise ValueError(f"accepted {label}")
    store = [encode("VFIL",0,0), encode("VST",0,0),encode("TDMA_ST",0,0,0),encode("WAIT",0),EXIT]
    read = [encode("TDMA_LD",0,0,0),encode("WAIT",0),EXIT]
    for label, cores in [("war",[read,store]),("raw",[store,read]),("waw",[store,store])]:
        try:
            run(label,cores+idle[1:])
        except ValueError as exc:
            require("cross-core" in str(exc), f"software check failed for {label}")
            require("REPLAY_PASS" in (dest / label / "replay.log").read_text(), "unexpected RTL fault")
        else:
            raise ValueError("cross-core race accepted")
    limit = [encode("LOOP",65535,17)]+[encode("VFIL",0,0)]*17+[EXIT]
    try:
        run("over_limit",[limit]+idle)
    except ValueError as exc:
        require("dynamic instruction limit" in str(exc), "wrong expansion guard")
    else:
        raise ValueError("accepted excessive work")
    long_results = None
    if long_test:
        fill = [encode("VFIL",i,0) for i in range(16)]
        max_static = (fill*4096)[:-1]+[EXIT]
        max_count = [encode("LOOP",65535,1),*fill[:1],EXIT]
        long_results = run("max_static_repeat",[max_static,max_count]+idle[1:])
    return dict(stress=stress,collective="REJECTED_UNSUPPORTED",trap_causes=traps,software_cross_core_rejections=3,
                projected_limit_rejections=1,long=long_results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--sim",choices=["iverilog","vcs"],default="iverilog")
    parser.add_argument("--long",action="store_true",help="exercise 65536-word ROM and 65535 repeats")
    args=parser.parse_args()
    dest=args.output.resolve()
    dest.mkdir(exist_ok=True,parents=True)
    require(not any(dest.iterdir()), "choose an empty output directory")
    decode = decode_tests(dest/"decode",args.sim)
    test_dir=dest/"control"
    test_dir.mkdir()
    result=check.invoke(check.compile_tb(args.sim,"control_tb",test_dir),test_dir,"control.log")
    require("CONTROL_PASS launches=18" in result, "control cases incomplete")
    tests=replay_tests(dest/"programs",args.sim,args.long)
    report=dict(status="PASS",sim=args.sim,abi=isa.ABI,decode=decode,control_launches=18,**tests)
    isa.write_json(dest/"summary.json",report)
    print(json.dumps(dict(status="PASS",decode=decode,control_launches=18,
                          trap_programs=len(tests["trap_causes"]),long=args.long)))


if __name__ == "__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        sys.exit(f"RTL regression failed: {exc}")
