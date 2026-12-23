"""NPU v0.3 timing for ordinary XY traffic and the native GEMM collective."""
import argparse
from array import array
from collections import Counter
import csv
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from npu import isa, machine, tensor
from npu.isa import require
from npu.panel.isa import collective
from npu.vector.timing import execution_cycles
from npu.sim import meshsim as wire

DEFAULT_BINARY = wire.DEFAULT_BINARY
TRACE = ("core,seq,pc,word,op,ready,issue,end,stall,engine,read_end,exec_start,"
         "exec_end,wb_start,txn,offer,dma_visible,vlm_reads,vlm_writes")
TILE = 512
VLM = 16                   # resource ids 0..15
ACC, LOCAL = VLM, VLM + 8  # resource ids 16..23 and 24+block
CORE_NODES = tuple(7 + i % 4 + 6*(i//4) for i in range(16))
SIDES = (6, 12, 18, 24, 11, 17, 23, 29)


@dataclass(frozen=True)
class Profile:
    placement: str = "xor8"
    df_width: int = 128
    local_width: int = 32
    local_start: int = 15
    tdma_start: int = 32
    tdma_interval: int = 32
    slave_latency: int = 50
    completion: int = 8
    vlm_words: int = 4
    vp_lanes: int = 16
    sfu_lanes: int = 16
    move_lanes: int = 32
    acc_latency: int = tensor.STAGES
    mma_interval: int = tensor.MMA_II

    def __post_init__(self):
        require(all(type(v) is int for k, v in asdict(self).items() if k != "placement"),
                "timing parameters must be integers")
        require(self.placement in ("xor8", "stripe8", "stripe12"), "bad placement")
        require(self.df_width in (32, 128), "bad DF width")
        require(self.local_width in (16, 32, 64, 128, 256, 512), "bad LSU width")
        require(self.vlm_words in (1, 2, 4), "bad VLM port width")
        require(self.tdma_interval >= 16, "endpoint requires >=16 cycles per block")
        require(min(self.tdma_start, self.completion, self.local_start, self.slave_latency) >= 0,
                "negative latency")
        require(min(self.vp_lanes, self.sfu_lanes, self.move_lanes, self.mma_interval, self.acc_latency) > 0,
                "invalid execution profile")
        require((self.acc_latency,self.mma_interval)==(tensor.STAGES,tensor.MMA_II),
                f"TensorCore requires {tensor.STAGES} stages and II={tensor.MMA_II}")

    @property
    def conversion(self):
        return 16 if self.df_width == 128 else 0

    def adapter(self):
        return dict(conversion=self.conversion, slave_latency=self.slave_latency,
                    completion=self.completion)


def vlm_map(slot, thread, word, warp=0):
    """Return partition, thread in part, group, bank, row of one 16-byte word."""
    require(0 <= slot < 16 and 0 <= thread < 16 and 0 <= word < 4 and 0 <= warp < 8,
            "bad VLM coordinates")
    offset = 4 * slot + word
    return thread // 4, thread % 4, warp % 4, offset % 4, offset // 4 + 200*(warp//4)


def vlm_cycles(words):
    # All aligned FP32 registers occupy the same banks in this single-warp model.
    locations = [vlm_map(0, t, w) for t in range(16) for w in range(4)]
    require(len({loc[:-1] for loc in locations}) == 64, "VLM intra-slot bank alias")
    return 4 // words


def check_geometry():
    """Cross-check the launch ABI, panel geometry and network adapter."""
    spec = isa.SPEC
    require(spec["core_count"] == len(CORE_NODES) == 16 and
            spec["mma_mnk"] == [16, 16, 16] and
            spec["core_spm_bytes"] == 16384*TILE and
            spec["shared_spm_bytes"] == 65536*TILE, "incompatible core geometry")
    require(len(set(CORE_NODES + SIDES)) == 24 and
            all(0 <= node < 36 for node in CORE_NODES + SIDES) and
            TILE == wire.TILE == 512 and wire.DF == 128 and
            wire.DMA_BEAT == 32 and wire.ENDPOINT_BEATS == 16, "adapter geometry")
    return dict(name="tile DMA", data_bits=8*wire.DMA_BEAT,
                max_beats=wire.ENDPOINT_BEATS, endpoints=len(CORE_NODES))


@lru_cache(maxsize=65536)
def route(core, block, store, placement):
    sides = (0, *SIDES[:4], 30, 5, *SIDES[4:], 35) if placement == "stripe12" else SIDES
    offset, stripe = divmod(block, len(sides))
    if placement == "xor8":
        stripe ^= offset & 7
    src, dst = CORE_NODES[core], sides[stripe]
    x, y = (src, dst) if store else (dst, src)
    links = []
    while x != y:
        if x % 6 != y % 6:
            step = 1 if x % 6 < y % 6 else -1
        else:
            step = 6 if x < y else -6
        links.append((x, x+step))
        x += step
    return src, dst, hex((dst << 30) + offset*TILE), tuple(links)


@lru_cache(maxsize=65536)
def decode(word, p):
    """Derive source/destination sets and per-engine service from the ISA."""
    name, args = isa.decode(word)
    d, a, b = (*args, None, None, None)[:3]
    move = (256 + p.move_lanes - 1)//p.move_lanes
    local = TILE//p.local_width
    src, dst, engine, latency, interval = (), None, "FE", 1, 1
    if name in ("TDMA_LD", "TDMA_ST"):
        engine, interval = "TDMA", p.tdma_interval
        if name == "TDMA_LD":
            dst = LOCAL+a
        else:
            src = (LOCAL+a,)
    elif name in ("LDS", "STS", "VST"):
        engine, interval = "LSU", local
        latency = p.local_start + local
        if name == "LDS":
            src, dst = (LOCAL+a,), d
        else:
            src, dst = (d+ACC if name == "STS" else d,), LOCAL+a
            latency += move
    elif name in ("MMA", "MMA.Z"):
        src = (a,) if a == b else (a, b)
        if name == "MMA":
            src += (ACC+d,)
        dst = ACC+d
        engine, latency, interval = "VMAT", p.acc_latency, p.mma_interval
    elif name in ("ACC2V", "V2ACC"):
        src, dst = ((ACC+a,), d) if name == "ACC2V" else ((a,), ACC+d)
        engine, latency, interval = "MOV", move, move
    elif name.startswith("V"):
        if name != "VFIL":
            src = (a, b) if "b:v" in isa.OPS[name] and a != b else (a,)
        dst = d
        if name in ("VEXP", "VRCP", "VRSQRT"):
            engine = "SFU"
        elif name in ("VRSUM", "VRMAX"):
            engine = "RED"
        elif name in ("VTRANS", "VROW", "VCOL"):
            engine = "PERM"
        else:
            engine = "VP"
        lanes = p.sfu_lanes if engine=="SFU" else p.vp_lanes
        latency = interval = execution_cycles(name,b,lanes)
    else:
        require(name in ("WAIT", "LOOP", "EXIT"), "missing timing rule")
    return name, d, a, b, src, dst, engine, latency, interval, sum(r < VLM for r in src), int(
        dst is not None and dst < VLM)


def prepare(programs, p):
    require(len(programs) == 16, "expected c00..c15")
    cores, paths = [], {}
    for core, prog in enumerate(programs):
        pcs = array("H", isa.expand(prog))
        ops = [(word, decode(word, p)) for word in prog]
        dma = {}
        for seq, pc in enumerate(pcs):
            inst = ops[pc][1]
            if inst[6] == "TDMA":
                name, token, _, block = inst[:4]
                store = name == "TDMA_ST"
                src, dst, address, path = route(core, block, store, p.placement)
                burst = wire.Burst(f"c{core:02d}.q{seq}", core, block, src, dst,
                                   "W" if store else "R", token, address)
                paths[burst] = path
                # Fit to isolated DF unicast. Feedback replaces this initialization.
                base = p.slave_latency + TILE//p.df_width + 4*(len(path)+1)
                if not store:
                    base += p.conversion
                dma[seq] = (burst, base)
        cores.append((pcs, ops, dma))
    return cores, paths


def find_free(busy, start, length):
    """First consecutive service interval on the single VLM R/W port."""
    while True:
        for t in range(start, start+length):
            if t in busy:
                start = t+1
                break
        else:
            return start


def schedule(cores, p, delays, writer=None, identity=None):
    offers, ends, stats = {}, [], []
    port = vlm_cycles(p.vlm_words)
    for core, (pcs, ops, dma) in enumerate(cores):
        front = drain = vector_free = 0
        matrix_writers = set()
        engines, ready, holds, tokens, busy = {}, {}, {}, {}, set()
        stall, stalls_op, counts, use = Counter(), Counter(), Counter(), Counter()
        for seq, pc in enumerate(pcs):
            word, inst = ops[pc]
            name, token, _, _, src, dst, engine, lat, ii, nr, nw = inst
            counts[name] += 1
            # npu_compute blocks all fetch in VECTOR until writeback.
            # Older matrix and DMA operations can still complete.
            issue = max(front,vector_free)
            if issue > front:
                stall["VECTOR"] += issue-front
            vector = engine in ("VP", "PERM", "RED", "SFU")
            if len(busy) > 256:
                busy = {t for t in busy if t >= front}
            txn = offer = visible = wb = ""
            if src:
                raw = max(ready[r] for r in src)
                if raw > issue:
                    stall["RAW"] += raw-issue
                    issue = raw
            if dst is not None:
                waw, war = ready.get(dst, 0), holds.get(dst, 0)
                # Fixed-order matrix writes to one tag may overlap. MOV
                # writers use a different pipe and still need WAW protection.
                if waw > issue and not (name == "MMA.Z" and dst in matrix_writers):
                    stall["WAW"] += waw-issue
                    issue = waw
                if war > issue:
                    stall["WAR"] += war-issue
                    issue = war
            # The two VLM taps capture both vector sources together.
            # Even VFIL needs the command capture edge, without a VLM read.
            read_len = (port if nr else 1) if vector else (0 if engine=="VMAT" else nr*port)
            if engine == "VMAT":
                use["VMAT_VLM_READS"] += nr
            available = engines.get(engine, 0) - read_len
            if available > issue:
                stall[engine] += available-issue
                issue = available
            if read_len and nr:
                service = find_free(busy, issue, read_len)
                stall["VLM"] += service-issue
                issue = service
                busy.update(range(issue, issue+read_len))
            if name == "WAIT":
                txn, visible = tokens.pop(token)
                if visible > issue:
                    stall["WAIT"] += visible-issue
                    issue = visible
            if name == "EXIT":
                stall["DRAIN"] += max(0, drain-issue)
                issue = max(issue, drain)
            start = issue+read_len
            engines[engine] = start+ii
            use[engine] += ii
            use["VLM_R"] += read_len if nr else 0
            use["VLM_W"] += nw*port
            finish = start+lat
            end = max(issue+1, finish)
            if engine == "TDMA":
                burst, base = dma[seq]
                txn = burst.txn
                offer = issue + p.tdma_start + (p.conversion if burst.op == "W" else 0)
                offers[burst] = offer
                visible = offer + delays.get(txn, base) + 1 + p.completion
                tokens[token] = (txn, visible)
                end = visible
            if nw:
                wb = find_free(busy, finish, port)
                busy.update(range(wb, wb+port))
                end = wb + port
                use["WB_QUEUE"] += wb-finish
            read_end = ""
            for r in src:
                # Snapshot VLM/ACC operands, but hold local reads through transfer.
                read_end = end if r >= LOCAL else max(issue+1, start)
                holds[r] = max(holds.get(r, 0), read_end)
            if dst is not None:
                ready[dst] = end
                if engine == "VMAT":
                    matrix_writers.add(dst)
                else:
                    matrix_writers.discard(dst)
            if vector:
                vector_free = end
            drain = max(drain, end)
            stalls_op[name] += issue-front
            if writer:
                writer.writerow((core, seq, pc, f"{word:016x}", name, front, issue, end, issue-front,
                                 engine, read_end, start, finish, wb, txn, offer, visible, nr, nw))
                identity.writerow((core, seq, pc, f"{word:016x}"))
            front = issue+1
        require(front == len(pcs) + sum(stall.values()), "front-end timeline mismatch")
        ends.append(front)
        stats.append(dict(ops=dict(counts), stalls=dict(stall), stall_by_op=dict(stalls_op),
                          service=dict(use), instructions=len(pcs)))
    critical = ends.index(max(ends))
    info = dict(cycles=max(ends), critical_core=critical, core_ends=ends, per_core=stats,
                wait_cycles=sum(s["stalls"].get("WAIT", 0) for s in stats),
                transactions=len(offers), bytes=len(offers)*TILE,
                dynamic=sum(len(pcs) for pcs, _, _ in cores))
    return offers, info


def pressure(offers, paths, p):
    """One deterministic payload queue pass. Used only in the fast search proxy."""
    free, completed = {}, {}
    beats = TILE//p.df_width
    def launch(b):
        return offers[b] + (p.slave_latency + 2*(len(paths[b])+1) if b.op == "R" else 0)
    for b in sorted(offers, key=launch):
        path = paths[b]
        t = initial = launch(b)
        for link in ((-1, path[0][0]), *path, (path[-1][1], -1)):
            t = max(t, free.get(link, 0))
            free[link] = t+beats
            t += 2
        queue = t-initial-2*(len(path)+2)
        completed[b.txn] = offers[b] + p.slave_latency + 4*(len(path)+1) + beats + queue
    return wire.adapter(offers, completed, p.adapter())[0]


def estimate(programs, profile=Profile()):
    """Fast deterministic proxy for prevalidated programs. No subprocess or file I/O."""
    if collective(programs):
        from npu.panel.timing import predict
        info,_ = predict(programs)
        # Multicast and two-hop C returns use reserved hardware. A
        # unicast XY link count or traffic profile is inapplicable here.
        info.update(status="PREDICTED_RTL_EDGES", measurement="UNMEASURED", rounds=0,
                    byte_hops=None)
        return info
    cores, paths = prepare(programs, profile)
    offers, info = schedule(cores, profile, {})
    if paths:
        _, info = schedule(cores, profile, pressure(offers, paths, profile))
    info.update(status="ANALYTICAL_ESTIMATE", measurement="UNMEASURED", rounds=0,
                byte_hops=sum(map(len, paths.values()))*TILE)
    return info


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def replay(program, out, mesh_binary=DEFAULT_BINARY, profile=Profile(), pause=False,
           max_rounds=128, timeout=30, shared_blocks=65536, compare_trace=()):
    """Run semantic preflight and publish summary only after a fixed point."""
    p = profile
    require(max_rounds > 0 and timeout > 0, "invalid replay limits")
    endpoint = check_geometry()
    programs = isa.load_programs(program)
    preflight = machine.verify(programs, shared_blocks)
    if collective(programs):
        from npu.panel.timing import predict
        require(not pause, "AXI feedback pause is inapplicable to the reserved collective")
        info,rows = predict(programs,shared_blocks,trace=True)
        out = Path(out)
        out.mkdir(parents=True,exist_ok=False)
        wire.write_csv(out/"panel.csv","cycle,step,a,b,slot,zero,retire,dest,mask,addr,queue,blocked",rows)
        with (out/"trace.csv").open("w",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(("core","seq","pc","word"))
            for z,rom in enumerate(programs):
                for pc,word in enumerate(rom):
                    writer.writerow((z,pc,pc,f"{word:016x}"))
        identity=digest(out/"trace.csv")
        for path in compare_trace:
            require(digest(path)==identity, f"collective issue identity mismatch vs {path}")
        info.update(abi=isa.ABI,status="PREDICTED_RTL_EDGES", measurement="UNMEASURED",
                    shared_blocks=shared_blocks,trace_sha256=identity,rounds=0,byte_hops=None,
                    compared_issue_traces=len(compare_trace),isa_sha256=isa.sha(isa.ISA_FILE))
        isa.write_json(out/"summary.json",info)
        return info
    cores, paths = prepare(programs, p)
    links = Counter()
    for path in paths.values():
        for link in path:
            links[link] += TILE
    offers, info = schedule(cores, p, {})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rounds, evidence, meta, delays = [], [], {}, {}
    if paths:
        binary = Path(mesh_binary).resolve()
        for iteration in range(1, max_rounds+1):
            with tempfile.TemporaryDirectory(dir=out) as temp:
                tmp = Path(temp)
                delays, meta, evidence = wire.simulate(binary, tmp, offers, links, p.adapter(),
                                                       pause, timeout)
                updated, info = schedule(cores, p, delays)
                changes = sum(updated[k] != v for k, v in offers.items())
                rounds.append((iteration, changes, info["cycles"]))
                wire.write_csv(out/"iterations.csv", "round,changed_offers,cycles", rounds)
                if not changes:
                    shutil.move(str(tmp/"mesh"), out/"mesh")
                    for f in ("mesh.cfg", "axi.csv"):
                        shutil.move(str(tmp/f), out/f)
                    break
                offers = updated
        else:
            raise RuntimeError("DMA offers did not converge; no summary produced")
    else:
        wire.write_csv(out/"iterations.csv", "round,changed_offers,cycles", [])
    require(preflight["dynamic"] == info["dynamic"], "trace length mismatch")
    with (out/"core.csv").open("w", newline="") as stream, (out/"trace.csv").open("w", newline="") as ids:
        writer = csv.writer(stream)
        writer.writerow(TRACE.split(","))
        identity = csv.writer(ids, lineterminator="\n")
        identity.writerow(("core", "seq", "pc", "word"))
        require(schedule(cores, p, delays, writer, identity) == (offers, info), "trace drift")
    trace_sha = digest(out/"trace.csv")
    for path in compare_trace:
        require(digest(path) == trace_sha, f"issue identity mismatch vs {path}")
    wire.write_csv(out/"adapter.csv", wire.ADAPTER_HEADER, evidence)
    hashes = {f"c{i:02d}.bin": hashlib.sha256(isa.pack(prog)).hexdigest()
              for i, prog in enumerate(programs)}
    inputs = (isa.ISA_FILE, Path(wire.__file__), Path(tensor.__file__),
              Path(isa.__file__), Path(machine.__file__), Path(__file__))
    sources = {str(path.relative_to(ROOT)): isa.sha(path) for path in inputs}
    info.update(status="HYBRID_ESTIMATE" if paths else "ANALYTICAL_ESTIMATE",
                measurement="UNMEASURED", rtl_correlation="NOT_RUN", abi=isa.ABI,
                timebase="COMMON_ABSTRACT_CYCLE_NO_CDC", endpoint=endpoint,
                fabric="BookSim2 6x6 XY DF unicast" if paths else "NO_DMA",
                profile=asdict(p), pause=pause, placement=p.placement,
                shared_blocks=shared_blocks, trace_sha256=trace_sha,
                compared_issue_traces=len(compare_trace),
                reads=sum(b.op == "R" for b in paths), dma_beats=len(paths)*16,
                df_beats=len(paths)*TILE//p.df_width, byte_hops=sum(links.values()),
                df_flit_hops=sum(links.values())//p.df_width, rounds=len(rounds),
                program_sha256=hashes, isa_sha256=isa.sha(isa.ISA_FILE),
                source_sha256=sources,
                adapter_sha256=isa.sha(wire.__file__), timing_sha256=isa.sha(__file__),
                mesh_sha256=isa.sha(binary) if paths else None,
                model_revision=meta.get("model_revision"), booksim_commit=meta.get("booksim_commit"))
    isa.write_json(out/"summary.json", info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mesh-binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--pause", action="store_true", help="pause node 7 master_R in [0,512)")
    parser.add_argument("--max-rounds", type=int, default=128)
    parser.add_argument("--shared-blocks", type=int, default=65536)
    parser.add_argument("--compare-trace", type=Path, action="append", default=[],
                        help="require exact issue identity match against a trace.csv, repeatable")
    parser.add_argument("--timeout", type=float, default=30)
    for key, default in asdict(Profile()).items():
        parser.add_argument("--"+key.replace("_", "-"), type=type(default), default=default)
    args = vars(parser.parse_args())
    profile = Profile(**{key: args.pop(key) for key in asdict(Profile())})
    summary = replay(profile=profile, **args)
    print(json.dumps({k: summary[k] for k in ("status", "cycles", "transactions", "bytes",
                                              "rounds", "wait_cycles")}))


if __name__ == "__main__":
    main()
