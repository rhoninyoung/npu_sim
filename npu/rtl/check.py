"""Run NPU v0.3 noncollective control RTL and compare its issue sequence against the ISA."""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from npu import isa, machine

SOURCES = [HERE / f"npu_{name}.sv" for name in ("decode", "core_ctrl", "cluster")]


def tool(name):
    path = shutil.which(name)
    if not path and name in ("iverilog", "vvp"):
        bins = sorted((ROOT / ".local/tools/icarus-verilog").glob(f"*/bin/{name}"))
        path = str(bins[-1]) if bins else None
    if not path:
        raise ValueError(f"{name} unavailable")
    return path


def invoke(cmd, dest, log):
    with (dest / log).open("w") as output:
        result = subprocess.run(cmd, cwd=dest, stdout=output, stderr=subprocess.STDOUT)
    lines = (dest / log).read_text(errors="replace")
    if result.returncode:
        raise ValueError(f"{log} failed\n{lines[-1600:]}")
    return lines


def compile_tb(sim, top, dest):
    files = [str(s) for s in SOURCES + [HERE / (top + ".sv")]]
    if sim == "iverilog":
        command = [tool("iverilog"), "-g2012", "-s", top, "-o", "sim.vvp", *files]
        runtime = [tool("vvp"), "sim.vvp"]
    elif sim == "vcs":
        command = [tool("vcs"), "-full64", "-sverilog", "-top", top, "-o", "simv", *files]
        runtime = ["./simv"]
    else:
        raise ValueError(sim)
    invoke(command, dest, "build.log")
    return runtime


def stage(programs, dest):
    with (dest / "sizes.hex").open("w") as sizes, (dest / "program.hex").open("w") as rom:
        for i, prog in enumerate(programs):
            sizes.write(f"{len(prog):05x}\n")
            rom.write(f"@{i*65536:x}\n")
            for w in prog:
                rom.write(f"{w:016x}\n")


def compare(programs, dest):
    expected = [isa.expand(p) for p in programs]
    counters = [0]*16
    last = [-1]*16
    with tempfile.TemporaryDirectory(dir=dest) as tmp, ExitStack() as stack:
        paths = [Path(tmp) / str(i) for i in range(16)]
        out = [stack.enter_context(p.open("w")) for p in paths]
        with (dest / "timeline.csv").open() as rows:
            for row in csv.DictReader(rows):
                cycle, i, seq, pc = (int(row[k]) for k in ("cycle","core","seq","pc"))
                isa.require(0 <= i < 16 and cycle > last[i], "invalid issue cycle or core")
                isa.require(counters[i] == seq and pc == next(expected[i], None)
                            and row["word"] == f"{programs[i][pc]:016x}",
                            f"RTL issue mismatch at core={i} seq={seq} pc={pc}")
                out[i].write(f"{i},{seq},{pc},{row['word']}\n")
                counters[i] += 1
                last[i] = cycle
        for i in range(16):
            isa.require(next(expected[i], None) is None, f"core {i} trace truncated")
        stack.close()
        with (dest / "trace.csv").open("w") as trace:
            trace.write("core,seq,pc,word\n")
            for path in paths:
                with path.open() as part:
                    shutil.copyfileobj(part, trace)
    return counters


def replay(programs, dest, runtime, blocks, seed):
    isa.require(1 <= blocks <= 65536 and 0 <= seed < 1000000000, "invalid blocks or seed")
    stage(programs, dest)
    # Bound the host watchdog even for corrupt ROMs. Do not feed expected PCs to RTL.
    count = max(len(p) + sum(max((w >> 16 & 65535)-1, 0) * (w & 65535)
                            for w in p if w >> 56 == 64) for p in programs)
    isa.require(count <= isa.MAX_DYNAMIC, "projected dynamic instruction limit exceeded")
    log = invoke([*runtime, f"+SHARED={blocks}", f"+LIMIT={count*14+20}", f"+SEED={seed}"],
                 dest, "replay.log")
    marker = re.search(r"^REPLAY_PASS (.+)$", log, re.M)
    isa.require(marker, "missing RTL success marker")
    metrics = {k:int(v) for k,v in re.findall(r"(\w+)=(\d+)", marker.group(1))}
    ref = machine.verify(programs, blocks)
    counts = compare(programs, dest)
    isa.require(sum(counts) == metrics["issues"] == ref["dynamic"], "issue count mismatch")
    return dict(status="PASS", abi=isa.ABI, scope="control RTL with synthetic handshakes",
                seed=seed, shared_blocks=blocks, per_core=counts, dynamic=sum(counts),
                static=ref["static"], trace_sha256=isa.sha(dest / "trace.csv"), **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--sim", choices=["iverilog", "vcs"], default="iverilog")
    parser.add_argument("--shared-blocks", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    dest = args.out_dir.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    isa.require(not any(dest.iterdir()), "choose an empty output directory")
    runtime = compile_tb(args.sim, "replay_tb", dest)
    report = replay(isa.load_programs(args.program_dir), dest, runtime, args.shared_blocks, args.seed)
    report["sim"] = args.sim
    isa.write_json(dest / "summary.json", report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f"RTL check failed: {exc}")
