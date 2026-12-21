#!/usr/bin/env python3
"""Independent scalar and full-tile checks of the spatial FP16/BF16 RTL."""

import argparse
import csv
import hashlib
import json
import random
import shutil
import struct
import subprocess
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent.parent
PKG = SRC / "npu_fp.sv"
TILE = SRC / "npu_fp_tile.sv"


def tool(name, folder):
    local = ROOT / ".local/tools" / folder / "bin" / name
    if local.exists():
        return local
    path = shutil.which(name)
    if not path:
        raise RuntimeError("Missing tool: " + name)
    return Path(path)


def run(directory, cmd, log, *, expect_failure=False):
    with (directory / log).open("w") as f:
        p = subprocess.run(cmd, cwd=directory, stdout=f, stderr=subprocess.STDOUT)
    output = (directory / log).read_text()
    if (p.returncode != 0) != expect_failure:
        raise RuntimeError(f"{cmd} exit {p.returncode}, see {directory / log}\n{output[-1000:]}")
    return output


def compile_sim(directory, top, files, *args):
    run(directory, [tool("iverilog", "icarus-verilog/13.0"), "-g2012",
                    "-s", top, "-o", "run.vvp", *args, *files], "compile.log")


def simulate(directory, expected, *, negative=False):
    text = run(directory, [tool("vvp", "icarus-verilog/13.0"), "run.vvp"],
               "simulation.log", expect_failure=negative)
    if expected not in text.splitlines() and not (negative and expected in text):
        raise RuntimeError(f"Missing {expected} in {directory}/simulation.log")


def build_oracle(directory):
    oracle = directory / "oracle"
    run(directory, ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    "-O2", "-fno-fast-math", "-ffp-contract=off",
                    SRC / "oracle.cpp", "-o", oracle], "oracle_build.log")
    return oracle


def scalar(directory, oracle, random_count):
    directory.mkdir(exist_ok=True)
    with (directory / "scalar.txt").open("w") as out:
        subprocess.run([oracle, "scalar", str(random_count)], stdout=out, check=True)
    compile_sim(directory, "scalar_tb", [PKG, SRC / "scalar_tb.sv"])
    n = 2*(65536 + 27**3 + random_count) + 3
    simulate(directory, f"PASS scalar={n}")
    return {"cases": n, "widen_codes_per_dtype": 65536,
            "special_triples_per_dtype": 27**3, "random_per_dtype": random_count,
            "extra_directed": 3, "random_seed": 0x16a16b}


def pack(words, digits=8):
    return "".join(f"{w:0{digits}x}" for w in reversed(words))


def fp32(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def evaluate(oracle, bf, zero, a, b, seed):
    assert len(a) == len(b) == len(seed) == 256
    text = f"{bf} {zero} " + " ".join(f"{v:x}" for v in a + b + seed)
    answer = subprocess.check_output([oracle, "tiles"], input=text, text=True)
    words = [tuple(int(x, 16) for x in line.split()) for line in answer.splitlines()]
    assert len(words) == 256
    acc, store = zip(*words)
    return bf, zero, a, b, seed, list(acc), list(store)


def samples(oracle):
    rng = random.Random(0x16016)
    def normal():
        return [fp32(rng.uniform(-3, 3)) for _ in range(256)]
    special = [0, 0x80000000, 0x7f800000, 0xff800000, 0x7fc12345, 0xff800123,
               0x00010000, 0x00800000, 0x3f803000, 0x47800000, 0x7f7fffff,
               0xff7fffff, 0x3f818000, 0x3f808000, 0xbf800000, 0x33800000]
    batch = []
    for bf in [0, 1]:
        batch.append(evaluate(oracle, bf, 1, normal(), normal(), [0x7fc00000]*256))
        # Only the FP32 accumulator crosses K16 boundaries.
        batch.append(evaluate(oracle, bf, 0, normal(), normal(), batch[-1][5]))
    for bf in [0, 1]:
        batch.append(evaluate(oracle, bf, 0, special*16, normal(), special[::-1]*16))
        batch.append(evaluate(oracle, bf, 0, normal(), normal(), normal()))
        batch.append(evaluate(oracle, bf, 1, [rng.getrandbits(32) for _ in range(256)],
                              normal(), normal()))
    # Distinguish a fused update from a rounded product and a serial sum
    # from a reassociated tree. All lanes give identical results per case.
    for a0, b0, seed0 in [([2.0**120], [2.0**8], -2.0**127),
                          ([2.0**30, 1., -2.0**30], [1.]*3, 0.)]:
        a = [fp32(x) for x in (a0 + [0.]*(16-len(a0)))*16]
        b = [fp32(x) for x in (b0 + [0.]*(16-len(b0))) for _ in range(16)]
        batch.append(evaluate(oracle, 1, 0, a, b, [fp32(seed0)]*256))
    assert batch[-2][5] == [0x7f000000]*256 and batch[-1][5] == [0]*256
    return batch


def stimulus(directory, batch, lanes, stress=True):
    rng = random.Random(0x16216)
    pending = None
    beat = 0
    cycles = completed = 0
    steps = 16 // lanes
    with (directory / "tile.txt").open("w") as f:
        def cycle(item=None, reset=False, ready=True):
            nonlocal pending, beat, cycles, completed
            valid = item is not None
            can_accept = not reset and (pending is None or ready)
            publish = not reset and pending is not None
            if valid:
                bf, zero, a, b, seed, acc, store = item
                krange = range(beat*lanes, (beat+1)*lanes)
                left = pack([a[m*16+k] for k in krange for m in range(16)])
                right = pack([b[k*16+n] for k in krange for n in range(16)])
                bits = pack(seed) if beat == 0 else "0"
                # Only the first transfer may set dtype or zero the accumulator.
                mode = bf ^ int(beat != 0)
                clear = zero ^ int(beat != 0)
            else:
                mode, clear, left, right, bits = 0, 0, "0", "0", "0"
            expected = pending if publish else (0, "0", "0")
            print(int(not reset), int(valid), mode, clear, int(ready), left, right, bits,
                  int(can_accept), int(publish), *expected, file=f)
            cycles += 1
            if reset:
                beat = 0
                pending = None
            if publish and ready:
                pending = None
                completed += 1
            if can_accept and valid:
                beat = (beat + 1) % steps
                if beat == 0:
                    pending = bf, pack(acc), pack(store, 4)
                return True
            return False

        cycle(reset=True)
        for idx, tile in enumerate(batch):
            if stress and idx == 4:
                for _ in range(3):
                    cycle(tile, ready=False)
            for _ in range(steps):
                if stress and idx >= 5 and rng.randrange(4)==0:
                    cycle(ready=bool(rng.getrandbits(1)))
                while not cycle(tile, ready=not stress or idx < 5 or rng.randrange(3)!=0):
                    pass
        if stress:
            cycle(ready=False)
        cycle()
        cycle()
        if stress:
            if steps > 1:
                for _ in range(steps//2):
                    cycle(batch[0])
                cycle(reset=True)
            for _ in range(steps):
                cycle(batch[1])
            cycle(ready=False)
            cycle(reset=True, ready=False)
            cycle()
            for _ in range(steps):
                cycle(batch[2])
            cycle()
            cycle()
    assert completed == len(batch)+int(stress)
    return cycles, completed


def tile_check(directory, batch, lanes, stress=True, feedback=False):
    if feedback and stress:
        raise ValueError("feedback requires a continuous stream of K tiles")
    directory.mkdir(exist_ok=True)
    cycles, outputs = stimulus(directory, batch, lanes, stress)
    compile_sim(directory, "tile_tb", [PKG, TILE, SRC / "tile_tb.sv"],
                f"-Ptile_tb.K_PAR={lanes}", f"-Ptile_tb.FEEDBACK={int(feedback)}")
    simulate(directory, f"PASS K_PAR={lanes} edges={cycles} outputs={outputs}")
    with (directory / "trace.csv").open() as f:
        trace = list(csv.DictReader(f))
    seen = [int(r["cycle"]) for r in trace if r["out_valid"] == r["out_ready"] == "1"]
    assert len(seen)==outputs and len(trace)==cycles
    steps = 16 // lanes
    assert seen[:3] == [1+steps*i for i in (1,2,3)]
    stalls = sum(r["out_valid"]=="1" and r["out_ready"]=="0" for r in trace)
    if stress:
        assert stalls >= 5
    return {"k_parallel": lanes, "fma_instances": lanes*256, "edges": cycles,
            "outputs": outputs, "fp32_and_store_lanes_checked": outputs*256,
            "out_stall_cycles": stalls, "no_stall_first_three_result_edges": seen[:3],
            "no_stall_ii_cycles": seen[1]-seen[0]}


def negative_check(source):
    neg = source / "negative"
    neg.mkdir(exist_ok=True)
    shutil.copyfile(source / "run.vvp", neg / "run.vvp")
    with (source / "tile.txt").open() as stim, (neg / "tile.txt").open("w") as f:
        for idx, row in enumerate(stim):
            fields = row.split()
            if fields[9] == "1":
                fields[-1] = f"{int(fields[-1],16)^1:x}"
                print(*fields, file=f)
                break
            f.write(row)
        else:
            raise RuntimeError("no output to corrupt")
    simulate(neg, f"result mismatch cycle={idx} lane=0", negative=True)
    return {"store_lane_0_bitflip_detected_at_edge": idx}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lanes", type=int, nargs="+", choices=(1,2,4,8,16), default=[1,16])
    parser.add_argument("--random-count", type=int, default=20000)
    args = parser.parse_args()
    if args.random_count < 0:
        parser.error("negative vector count")
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    summary = out / "summary.json"
    summary.write_text('{"status":"RUNNING"}\n')
    run(out, [tool("verilator", "verilator/5.054"), "--lint-only", "-Wall",
              "--top-module", "npu_fp_tile", PKG, TILE], "lint.log")
    oracle = build_oracle(out)
    results = {"status": "PASS", "abi": json.loads((ROOT / "npu/spec/isa.json").read_bytes())["abi"],
               "scope": "standalone FP16/BF16 16x16x16 RTL, no PPA or integrated core claim",
               "oracle": "C++17 std::fma, _Float16, integer BF16 RNE",
               "lint": "Verilator -Wall K_PAR=1", "simulation": "Icarus",
               "scalar": scalar(out / "scalar", oracle, args.random_count)}
    batch = samples(oracle)
    results["tiles"] = [tile_check(out / f"k{p}", batch, p) for p in args.lanes]
    results["negative"] = negative_check(out / f"k{args.lanes[0]}")
    results["source_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [PKG,TILE,SRC / "oracle.cpp",SRC / "scalar_tb.sv",
                                          SRC / "tile_tb.sv",Path(__file__)]}
    summary.write_text(json.dumps(results, indent=2)+"\n")
    print(summary.read_text())


if __name__ == "__main__":
    main()
